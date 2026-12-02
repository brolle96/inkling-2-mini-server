// The "dist" sampler (pick a token from the probabilities of all candidates) on a vocabulary of 200,058 tokens
// (Inkling 2 Mini): what it costs and whether our vector code returns exactly what the plain loop returns.
//
//   bench-sampler-vocab            the engine's dist sampler, on a candidate list and straight from the logits, against
//                                  a copy of the plain loop: the picked token and every probability must have the same bits
//   bench-sampler-vocab exp-all    llama_expf4 against the C library's expf for EVERY float with |x| < 88 (2.2 billion
//                                  values), and expf for every float below its underflow limit (must be exactly 0)
#include "llama.h"
#include "../src/llama-expf-avx2.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

static const int n_vocab = 200058;

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- the plain loop of llama_sampler_dist_apply, copied: the reference ----
static void dist_plain(llama_token_data_array * cur_p, std::mt19937 & rng) {
    if (cur_p->size == 0) { cur_p->selected = -1; return; }
    cur_p->selected = 0;
    std::uniform_real_distribution<double> dist(0.0f, 1.0f);
    if (cur_p->size == 1) { (void) dist(rng); cur_p->data[0].p = 1.0f; return; }
    float max_l = cur_p->data[0].logit;
    if (!cur_p->sorted) {
        for (size_t i = 1; i < cur_p->size; ++i) { max_l = std::max(max_l, cur_p->data[i].logit); }
    }
    double sum_cum = 0.0f;
    for (size_t i = 0; i < cur_p->size; ++i) {
        float p = expf(cur_p->data[i].logit - max_l);
        cur_p->data[i].p = p;
        sum_cum += p;
    }
    const double rnd = dist(rng);
    double sum_run = 0.0f;
    const double sum_tgt = sum_cum*rnd;
    bool found = false;
    for (size_t i = 0; i < cur_p->size; ++i) {
        if (!found) {
            sum_run += cur_p->data[i].p;
            if (sum_run >= sum_tgt) { cur_p->selected = i; found = true; }
        }
        cur_p->data[i].p /= sum_cum;
    }
    if (!found) { cur_p->selected = cur_p->size - 1; }
}

#ifdef LLAMA_HAVE_EXPF4
LLAMA_EXPF4_TARGET static void exp_range(uint32_t b0, uint32_t b1, std::atomic<uint64_t> * n_bad, std::atomic<uint64_t> * n_done, uint32_t * first_bad) {
    uint64_t bad = 0, done = 0;
    for (uint32_t sign = 0; sign < 2; sign++) {
        for (uint64_t b = b0; b < b1; b += 4) {
            alignas(16) float xs[4], ys[4];
            uint32_t bits[4];
            for (uint32_t j = 0; j < 4; j++) {
                bits[j] = (uint32_t) std::min<uint64_t>(b + j, 0x42afffffu) | (sign << 31);
                memcpy(&xs[j], &bits[j], 4);
            }
            _mm_store_ps(ys, llama_expf4(_mm_load_ps(xs)));
            for (uint32_t j = 0; j < 4; j++) {
                const float ref = expf(xs[j]);
                if (memcmp(&ref, &ys[j], 4) != 0) { if (bad++ == 0) { *first_bad = bits[j]; } }
            }
            done += 4;
        }
    }
    *n_bad += bad; *n_done += done;
}

static int exp_all() {
    if (!llama_expf4_cpu_ok()) { printf("this processor has no AVX2+FMA\n"); return 1; }
    const uint32_t lim = 0x42b00000u;   // the bits of 88.0f
    const int n_thr = 12;
    std::atomic<uint64_t> n_bad{0}, n_done{0};
    std::vector<uint32_t> first_bad(n_thr, 0);
    std::vector<std::thread> th;
    const double t0 = now_us();
    for (int t = 0; t < n_thr; t++) {
        const uint32_t b0 = (uint32_t) ((uint64_t) lim*t/n_thr) & ~3u, b1 = t == n_thr - 1 ? lim : ((uint32_t) ((uint64_t) lim*(t + 1)/n_thr) & ~3u);
        th.emplace_back(exp_range, b0, b1, &n_bad, &n_done, &first_bad[t]);
    }
    for (auto & t : th) { t.join(); }
    printf("llama_expf4 against expf() for every float with |x| < 88, both signs: %llu values compared, %llu differ (%.1f s)\n",
        (unsigned long long) n_done.load(), (unsigned long long) n_bad.load(), (now_us() - t0)/1e6);
    for (int t = 0; t < n_thr; t++) { if (first_bad[t]) { printf("  a differing input: bits %08x\n", first_bad[t]); } }

    // the sampler sets exp() to 0 for x below the underflow limit without calling expf: is expf exactly +0 for all of them?
    uint64_t n_low = 0, bad_low = 0;
    {
        const float lim_f = -0x1.9fe368p6f;
        uint32_t lim_bits; memcpy(&lim_bits, &lim_f, 4);
        for (uint64_t b = (uint64_t) lim_bits + 1; b <= 0xff800000u; b++) {   // every negative float below the limit, up to -infinity
            const uint32_t bb = (uint32_t) b; float x; memcpy(&x, &bb, 4);
            const float r = expf(x); uint32_t rb; memcpy(&rb, &r, 4);
            n_low++; bad_low += rb != 0;
        }
        const float at = expf(lim_f); uint32_t ab; memcpy(&ab, &at, 4);
        printf("expf() for every float below %a down to -infinity: %llu values, %llu are not exactly +0 (at the limit itself expf gives bits %08x)\n",
            (double) lim_f, (unsigned long long) n_low, (unsigned long long) bad_low, ab);
    }
    return n_bad.load() || bad_low ? 1 : 0;
}
#else
static int exp_all() { printf("no vector exp on this platform\n"); return 1; }
#endif

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "exp-all") { return exp_all(); }

    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    struct set_t {
        std::string name; std::vector<std::vector<float>> l; bool sorted;
        set_t(const std::string & n, const std::vector<std::vector<float>> & v, bool s = false) : name(n), l(v), sorted(s) {}
    };
    const auto base = [&](int n = n_vocab) {
        std::vector<std::vector<float>> v(6, std::vector<float>(n));
        for (auto & l : v) {
            for (auto & x : l) { x = nd(rng) - 6.0f; }
            for (int i = 0; i < 30; i++) { l[rng() % n] = 8.0f + nd(rng); }
        }
        return v;
    };

    // ---- dist: the engine's sampler against the plain loop ----
    printf("dist sampler (pick from the probabilities of all candidates) against a copy of the plain loop:\n");
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<set_t> sets;
    sets.push_back(set_t("like real logits (bell curve and 30 likely tokens)", base()));
    { auto v = base(); for (auto & l : v) { for (int i = 0; i < n_vocab; i++) { if (rng() % 10 < 3) { l[i] = -inf; } } } sets.push_back(set_t("30% of the tokens ruled out (-infinity)", v)); }
    { auto v = base(); for (auto & l : v) { for (int i = 0; i < n_vocab; i++) { if (rng() % 10 != 0) { l[i] = -inf; } } l[5] = 3.0f; } sets.push_back(set_t("90% of the tokens ruled out", v)); }
    { auto v = base(); for (auto & l : v) { for (int i = 0; i < n_vocab; i++) { l[i] = l[i]*12.0f - 40.0f; } } sets.push_back(set_t("very wide range (many below the range of exp)", v)); }
    { auto v = base(); for (auto & l : v) { for (int i = 0; i < n_vocab; i++) { l[i] = -88.0f - 0.0001f*(float) (i % 200000) + (i % 7 == 0 ? 1.0f : 0.0f); } l[77] = 0.0f; } sets.push_back(set_t("values around the edges of exp's range", v)); }
    { auto v = base(); for (auto & l : v) { std::sort(l.begin(), l.end(), std::greater<float>()); } sets.push_back(set_t("sorted, marked as sorted", v, true)); }
    { auto v = base(); for (auto & l : v) { l[rng() % n_vocab] = 60.0f; } sets.push_back(set_t("one token far above the rest", v)); }
    { auto v = base(); for (auto & l : v) { std::fill(l.begin(), l.end(), 1.25f); } sets.push_back(set_t("all values equal", v)); }
    { auto v = base(); for (auto & l : v) { l[12345] = std::numeric_limits<float>::quiet_NaN(); } sets.push_back(set_t("a NaN inside", v)); }
    { auto v = base(); for (auto & l : v) { l[4321] = inf; } sets.push_back(set_t("+infinity inside", v)); }
    { auto v = base(); for (auto & l : v) { std::fill(l.begin(), l.end(), -inf); } sets.push_back(set_t("all -infinity", v)); }
    for (const int n : { 1, 2, 7, 1023, 1024, 1025, 1031, 1536, 4099, 65537 }) { sets.push_back(set_t("a list of " + std::to_string(n) + " tokens", base(n))); }

    int rc = 0;
    for (const auto & S : sets) {
        const size_t n = S.l[0].size();
        std::vector<llama_token_data> a(n), b(n), c(n);
        std::vector<float> lg(n), pdir(n);
        llama_sampler * dist  = llama_sampler_init_dist(1234);
        llama_sampler * dist2 = llama_sampler_init_dist(1234);   // for the way straight from the logits
        std::mt19937 rng_ref(1234);
        const int n_it = n > 100000 ? 240 : 2000;
        long bad_pick = 0, bad_p = 0, bad_other = 0, n_direct = 0;
        double t_fast = 0.0, t_plain = 0.0, t_direct = 0.0;
        for (int it = 0; it < n_it; it++) {
            const auto & l = S.l[it % S.l.size()];
            for (size_t i = 0; i < n; i++) { a[i] = b[i] = llama_token_data{ (llama_token) i, l[i] + 0.001f*(float) (it/6), 0.0f }; }
            llama_token_data_array aa = { a.data(), n, -1, S.sorted }, bb = { b.data(), n, -1, S.sorted };
            double t1 = now_us();
            llama_sampler_apply(dist, &aa);
            t_fast += now_us() - t1;
            t1 = now_us();
            dist_plain(&bb, rng_ref);
            t_plain += now_us() - t1;
            // straight from the logits; when that does not apply, the candidate list as the caller would
            for (size_t i = 0; i < n; i++) { lg[i] = b[i].logit; }
            double sum = 0.0;
            t1 = now_us();
            const int32_t sel = llama_sampler_dist_sample_logits(dist2, lg.data(), n, pdir.data(), &sum);
            t_direct += now_us() - t1;
            if (sel >= 0) {
                n_direct++;
                bad_pick += sel != bb.selected;
                for (size_t i = 0; i < n; i++) {
                    float p = pdir[i]; p /= sum;
                    bad_p += memcmp(&p, &b[i].p, 4) != 0;
                }
            } else {
                for (size_t i = 0; i < n; i++) { c[i] = llama_token_data{ (llama_token) i, lg[i], 0.0f }; }
                llama_token_data_array cc = { c.data(), n, -1, S.sorted };
                llama_sampler_apply(dist2, &cc);
                bad_pick += cc.selected != bb.selected;
            }
            bad_pick  += aa.selected != bb.selected;
            bad_other += aa.size != bb.size || aa.sorted != bb.sorted;
            for (size_t i = 0; i < n; i++) {
                bad_p     += memcmp(&a[i].p, &b[i].p, 4) != 0;
                bad_other += a[i].id != b[i].id || memcmp(&a[i].logit, &b[i].logit, 4) != 0;
            }
        }
        printf("  %-52s %4d draws: %ld other picks, %ld other probabilities, %ld other changes | plain loop %7.1f us, on the list %7.1f us, from the logits %7.1f us (%ld of %d)\n",
            S.name.c_str(), n_it, bad_pick, bad_p, bad_other, t_plain/n_it, t_fast/n_it, t_direct/n_it, n_direct, n_it);
        if (bad_pick || bad_p || bad_other) { rc = 1; }
        llama_sampler_free(dist);
        llama_sampler_free(dist2);
    }
    printf(rc ? "DIFFERENCES FOUND\n" : "all picks and all probabilities have the same bits\n");
    return rc;
}
