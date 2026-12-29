#include <juce_audio_utils/juce_audio_utils.h>
#include <array>
#include <vector>
#include <cmath>

// Linea de retardo circular con lectura interpolada
struct Delay {
    std::vector<float> buf; int w = 0;
    void prepare(int n) { buf.assign((size_t) n + 4, 0.0f); w = 0; }
    float read(float d) const {
        const int n = (int) buf.size();
        float r = (float) w - d; if (r < 0) r += (float) n;
        const int i = (int) r; const float f = r - (float) i;
        return buf[(size_t)(i % n)] * (1 - f) + buf[(size_t)((i + 1) % n)] * f;
    }
    void push(float x) { buf[(size_t) w] = x; w = (w + 1) % (int) buf.size(); }
};

using APVTS = juce::AudioProcessorValueTreeState;

static APVTS::ParameterLayout makeParams() {
    APVTS::ParameterLayout p;
    auto add = [&](const char* id, const char* name, float lo, float hi, float def) {
        p.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id, 1}, name, lo, hi, def));
    };
    add("mix",    "Mix (%)",              0, 100, 25);
    add("pre",    "Pre-delay (ms)",       0, 250, 20);
    add("size",   "Tamano",            0.3f, 2.0f, 1.0f);
    add("decay",  "Decay medios (s)",  0.2f, 12.0f, 2.0f);
    add("low",    "Decay graves (x)", 0.25f, 2.0f, 1.0f);
    add("high",   "Decay agudos (x)",  0.1f, 1.0f, 0.5f);
    add("xlow",   "Corte graves (Hz)",   80, 1000, 250);
    add("xhigh",  "Corte agudos (Hz)", 1500, 12000, 5000);
    add("duck",   "Ducking (%)",          0, 100, 0);
    add("rel",    "Ducking release (ms)",30, 1000, 250);
    return p;
}

class MiReverb : public juce::AudioProcessor {
public:
    MiReverb() : AudioProcessor(BusesProperties()
        .withInput("Input", juce::AudioChannelSet::stereo(), true)
        .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
        state(*this, nullptr, "PARAMS", makeParams()) {}

    void prepareToPlay(double rate, int) override {
        sr = (float) rate;
        for (auto& d : lines) d.prepare((int)(sr * 0.16f));
        for (auto& d : pre)   d.prepare((int)(sr * 0.26f));
        for (auto& c : diff) for (auto& d : c) d.prepare((int)(sr * 0.02f));
        lpLow.fill(0); lpHigh.fill(0); env = 0; phase = 0;
        sizeNow = get("size"); preNow = get("pre");
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& l) const override {
        return l.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && l.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void processBlock(juce::AudioBuffer<float>& audio, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        static constexpr float ms[8]  = {29.7f,37.1f,41.1f,43.7f,53.3f,59.9f,67.7f,73.1f};
        static constexpr float apMs[4] = {4.7f, 3.6f, 12.7f, 9.3f};
        const float mix = get("mix") * 0.01f, duck = get("duck") * 0.01f;
        const float size = get("size"), preMs = get("pre"), decay = get("decay");
        const float tLow = decay * get("low"), tHigh = decay * get("high");
        const float aLow  = 1 - std::exp(-juce::MathConstants<float>::twoPi * get("xlow") / sr);
        const float aHigh = 1 - std::exp(-juce::MathConstants<float>::twoPi * get("xhigh") / sr);
        const float att = 1 - std::exp(-1.0f / (0.005f * sr));
        const float rel = 1 - std::exp(-1.0f / (get("rel") * 0.001f * sr));
        const float smooth = 1 - std::exp(-1.0f / (0.1f * sr));

        float* L = audio.getWritePointer(0);
        float* R = audio.getWritePointer(1);
        std::array<float, 8> gM {}, gL {}, gH {};
        auto gain = [this](float len, float t60) { return std::pow(10.0f, -3.0f * len / (sr * t60)); };
        for (int i = 0; i < 8; ++i) {
            const float len = ms[i] * 0.001f * sr * size;
            gM[(size_t)i] = gain(len, decay);
            gL[(size_t)i] = gain(len, tLow);
            gH[(size_t)i] = gain(len, tHigh);
        }

        for (int n = 0; n < audio.getNumSamples(); ++n) {
            const float dry[2] = { L[n], R[n] };
            sizeNow += (size - sizeNow) * smooth;
            preNow  += (preMs - preNow) * smooth;

            // Pre-delay y difusion de entrada (2 all-pass por canal)
            float in[2];
            for (int c = 0; c < 2; ++c) {
                pre[(size_t)c].push(dry[c]);
                float x = pre[(size_t)c].read(1.0f + preNow * 0.001f * sr);
                for (int k = 0; k < 2; ++k) {
                    auto& ap = diff[(size_t)c][(size_t)k];
                    const float z = ap.read(apMs[c + 2 * k] * 0.001f * sr);
                    const float v = x + 0.6f * z;
                    ap.push(v);
                    x = z - 0.6f * v;
                }
                in[c] = x;
            }

            phase += 0.4f / sr; if (phase >= 1) phase -= 1;
            std::array<float, 8> out {};
            float sum = 0;
            for (int i = 0; i < 8; ++i) {
                const auto u = (size_t) i;
                const float mod = 4.0f * std::sin(juce::MathConstants<float>::twoPi * (phase + i / 8.0f));
                const float x = lines[u].read(ms[i] * 0.001f * sr * sizeNow + mod);
                // Decay en tres bandas: dos filtros shelving en serie
                lpLow[u] += aLow * (x - lpLow[u]);
                const float y = gM[u] * x + (gL[u] - gM[u]) * lpLow[u];
                const float r = gH[u] / gM[u];
                lpHigh[u] += aHigh * (y - lpHigh[u]);
                out[u] = r * y + (1 - r) * lpHigh[u];
                sum += out[u];
            }
            // Matriz Householder (ortogonal) y realimentacion
            for (int i = 0; i < 8; ++i)
                lines[(size_t)i].push(out[(size_t)i] - 0.25f * sum + 0.5f * in[i % 2]);

            const float wetL = 0.5f * (out[0] - out[2] + out[4] - out[6]);
            const float wetR = 0.5f * (out[1] - out[3] + out[5] - out[7]);

            const float peak = std::max(std::abs(dry[0]), std::abs(dry[1]));
            env += (peak > env ? att : rel) * (peak - env);
            const float g = 1 - duck * std::min(1.0f, env * 4.0f);

            L[n] = dry[0] * (1 - mix) + wetL * g * mix;
            R[n] = dry[1] * (1 - mix) + wetR * g * mix;
        }
    }

    juce::AudioProcessorEditor* createEditor() override { return new juce::GenericAudioProcessorEditor(*this); }
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "MiReverb"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 25.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& m) override {
        if (auto xml = state.copyState().createXml()) copyXmlToBinary(*xml, m);
    }
    void setStateInformation(const void* d, int n) override {
        if (auto xml = getXmlFromBinary(d, n)) state.replaceState(juce::ValueTree::fromXml(*xml));
    }
private:
    float get(const char* id) const { return state.getRawParameterValue(id)->load(); }
    APVTS state;
    std::array<Delay, 8> lines;
    std::array<Delay, 2> pre;
    std::array<std::array<Delay, 2>, 2> diff;
    std::array<float, 8> lpLow {}, lpHigh {};
    float sr = 44100, env = 0, phase = 0, sizeNow = 1, preNow = 0;
};

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new MiReverb(); }
