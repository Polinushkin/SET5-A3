#include <bits/stdc++.h>
using namespace std;

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

class RandomStreamGen {
public:
    RandomStreamGen(uint64_t seed = 1) : rng(seed) {}

    vector<string> generate(size_t n) {
        vector<string> s;
        s.reserve(n);
        for (size_t i = 0; i < n; i++) s.push_back(randString());
        return s;
    }

private:
    mt19937_64 rng;

    string randString() {
        static const string alphabet =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "abcdefghijklmnopqrstuvwxyz"
            "0123456789-";
        uniform_int_distribution<int> lenDist(1, 30);
        uniform_int_distribution<int> chDist(0, (int)alphabet.size() - 1);

        int len = lenDist(rng);
        string out;
        out.reserve(len);
        for (int i = 0; i < len; i++) out.push_back(alphabet[chDist(rng)]);
        return out;
    }
};

class HashFuncGen {
public:
    HashFuncGen(uint64_t seed = 1234567) : seed(seed) {}

    uint32_t hash32(const string& s) const {
        size_t base = std::hash<string>{}(s);
        uint64_t x = (uint64_t)base ^ seed;
        uint64_t y = splitmix64(x);
        return (uint32_t)(y & 0xFFFFFFFFu);
    }

private:
    uint64_t seed;
};

class HyperLogLog {
public:
    explicit HyperLogLog(int B) : B(B), m(1u << B), reg(m, 0) {}

    void add(uint32_t x) {
        uint32_t idx = x >> (32 - B);
        uint32_t w = x << B;

        int rem = 32 - B;
        uint8_t r;
        if (w == 0) {
            r = (uint8_t)(rem + 1);
        } else {
            r = (uint8_t)(__builtin_clz(w) + 1);
        }

        if (r > reg[idx]) reg[idx] = r;
    }

    double estimate() const {
        double alpha = alpha_m();
        double sum = 0.0;
        int zeros = 0;

        for (uint8_t v : reg) {
            sum += ldexp(1.0, -(int)v);
            if (v == 0) zeros++;
        }

        double E = alpha * (double)m * (double)m / sum;

        if (E <= 2.5 * (double)m && zeros > 0) {
            E = (double)m * log((double)m / (double)zeros);
        }

        const double TWO32 = 4294967296.0;
        if (E > (TWO32 / 30.0)) {
            double p = E / TWO32;
            if (p < 1.0) E = -TWO32 * log(1.0 - p);
        }

        return E;
    }

    int buckets() const { return (int)m; }

private:
    int B;
    uint32_t m;
    vector<uint8_t> reg;

    double alpha_m() const {
        if (m == 16) return 0.673;
        if (m == 32) return 0.697;
        if (m == 64) return 0.709;
        return 0.7213 / (1.0 + 1.079 / (double)m);
    }
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    const int B = 10;
    const int STREAMS = 30;
    const int STEPS = 20;
    const size_t N = 50000;

    RandomStreamGen gen(42);
    HashFuncGen hgen(777);

    ofstream out("hll_data.csv");
    out << "stream_id,step,t,exact,estimate\n";

    for (int sid = 0; sid < STREAMS; sid++) {
        vector<string> stream = gen.generate(N);

        HyperLogLog hll(B);
        unordered_set<string> exactSet;
        exactSet.reserve(N * 2);

        vector<size_t> checkpoints;
        checkpoints.reserve(STEPS);
        for (int s = 1; s <= STEPS; s++) {
            size_t t = (size_t)((long double)s * (long double)N / (long double)STEPS);
            if (t == 0) t = 1;
            checkpoints.push_back(t);
        }

        size_t nextIdx = 0;
        size_t nextT = checkpoints[nextIdx];

        for (size_t i = 0; i < N; i++) {
            const string& x = stream[i];
            exactSet.insert(x);
            uint32_t hx = hgen.hash32(x);
            hll.add(hx);

            if (i + 1 == nextT) {
                double est = hll.estimate();
                out << sid << "," << nextIdx << "," << (i + 1) << ","
                    << exactSet.size() << "," << fixed << setprecision(6) << est << "\n";

                nextIdx++;
                if (nextIdx >= checkpoints.size()) break;
                nextT = checkpoints[nextIdx];
            }
        }
    }

    return 0;
}
