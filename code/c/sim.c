#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static unsigned long long state;

static double uniform(void) {
    state += 0x9E3779B97F4A7C15ULL;
    unsigned long long z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return ((z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static int saved = 0;
static double spare;

static double normal(void) {
    if (saved) {
        saved = 0;
        return spare;
    }
    double u = uniform();
    double v = uniform();
    double r = sqrt(-2.0 * log(u));
    spare = r * sin(2 * M_PI * v);
    saved = 1;
    return r * cos(2 * M_PI * v);
}

static int solve(double *A, double *b, int n) {
    for (int c = 0; c < n; c++) {
        int p = c;
        double best = fabs(A[c * n + c]);
        for (int r = c + 1; r < n; r++) {
            if (fabs(A[r * n + c]) > best) {
                best = fabs(A[r * n + c]);
                p = r;
            }
        }
        if (best < 1e-300) return -1;
        if (p != c) {
            for (int k = 0; k < n; k++) {
                double t = A[c * n + k];
                A[c * n + k] = A[p * n + k];
                A[p * n + k] = t;
            }
            double t = b[c];
            b[c] = b[p];
            b[p] = t;
        }
        for (int r = c + 1; r < n; r++) {
            double f = A[r * n + c] / A[c * n + c];
            if (f == 0) continue;
            for (int k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
            b[r] -= f * b[c];
        }
    }
    for (int r = n - 1; r >= 0; r--) {
        double s = b[r];
        for (int k = r + 1; k < n; k++) s -= A[r * n + k] * b[k];
        b[r] = s / A[r * n + r];
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 13) {
        printf("usage: sim useNGD N K T rate0 c maxAlpha noise seed warm r0 every stopError startAnneal\n");
        return 1;
    }
    int useNGD = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);
    double T = atof(argv[4]);
    double rate0 = atof(argv[5]);
    double c = atof(argv[6]);
    double maxAlpha = atof(argv[7]);
    double noise = atof(argv[8]);
    state = strtoull(argv[9], 0, 10) * 7919ULL + 12345ULL;
    double warm = atof(argv[10]);
    double r0 = atof(argv[11]);
    double every = atof(argv[12]);
    double stopError = 0;
    double startAnneal = -1;
    if (argc > 13) stopError = atof(argv[13]);
    if (argc > 14) startAnneal = atof(argv[14]);

    double *W = calloc((size_t)K * N, sizeof(double));
    double *x = malloc(sizeof(double) * N);
    double *basis = malloc(sizeof(double) * K * N);
    double *step = malloc(sizeof(double) * K * N);
    double h[64], delta[64], Q[64 * 64], R[64 * 64];
    double big[64 * 64 * 64], rhs[64 * 64], smallInv[64 * 64], small[64 * 64], xin[64], v[64 * 64];
    double root = sqrt(T);

    for (int i = 0; i < K; i++) {
        double q = 0.5 * uniform();
        double need = q - r0 * r0 / T;
        if (need < 1e-6) need = 1e-6;
        double *w = W + (size_t)i * N;
        double size = 0;
        for (int k = K + i; k < N; k += K) {
            w[k] = normal();
            size += w[k] * w[k];
        }
        double s = sqrt(need / size);
        for (int k = K; k < N; k++) w[k] *= s;
        w[i] = r0 / root;
    }

    long steps = (long)(maxAlpha * N);
    double nextSave = 0;
    for (long mu = 0; mu <= steps; mu++) {
        double alpha = (double)mu / N;
        for (int i = 0; i < K; i++) {
            for (int j = i; j < K; j++) {
                double s = 0;
                double *a = W + (size_t)i * N;
                double *b = W + (size_t)j * N;
                for (int k = 0; k < N; k++) s += a[k] * b[k];
                Q[i * K + j] = s;
                Q[j * K + i] = s;
            }
            for (int n = 0; n < K; n++) R[i * K + n] = W[(size_t)i * N + n] * root;
        }
        if (alpha >= nextSave - 1e-12) {
            double e = 0;
            for (int i = 0; i < K; i++)
                for (int k = 0; k < K; k++)
                    e += asin(Q[i * K + k] / sqrt((1 + Q[i * K + i]) * (1 + Q[k * K + k])));
            for (int n = 0; n < K; n++) e += asin(T / (1 + T));
            for (int i = 0; i < K; i++)
                for (int n = 0; n < K; n++)
                    e -= 2 * asin(R[i * K + n] / sqrt((1 + Q[i * K + i]) * (1 + T)));
            e /= M_PI;
            double qmean = 0;
            for (int i = 0; i < K; i++) qmean += Q[i * K + i];
            qmean /= K;
            printf("%.6g %.8e\n", alpha, e);
            if (!isfinite(e) || qmean > 1e6) break;
            if (stopError > 0 && e < stopError) break;
            if (every > 0) nextSave = nextSave + every;
            else if (nextSave < 1) nextSave = nextSave + 0.1;
            else nextSave = nextSave * 1.05;
        }
        if (mu == steps) break;

        for (int k = 0; k < N; k++) x[k] = normal();
        double teacher = 0;
        double student = 0;
        for (int n = 0; n < K; n++) teacher += erf(root * x[n] / M_SQRT2);
        for (int i = 0; i < K; i++) {
            double s = 0;
            double *a = W + (size_t)i * N;
            for (int k = 0; k < N; k++) s += a[k] * x[k];
            h[i] = s;
            student += erf(s / M_SQRT2);
        }
        double miss = teacher - student + noise * normal();
        for (int i = 0; i < K; i++) delta[i] = sqrt(2 / M_PI) * exp(-h[i] * h[i] / 2) * miss;
        double rate = rate0;
        if (startAnneal >= 0) {
            if (alpha > startAnneal) rate = c / (alpha - startAnneal + c / rate0);
        } else if (c > 0 && alpha > 0 && c / alpha < rate) {
            rate = c / alpha;
        }
        double f = rate / N;

        if (useNGD == 0 || alpha < warm) {
            for (int i = 0; i < K; i++) {
                double *a = W + (size_t)i * N;
                double s = f * delta[i];
                for (int k = 0; k < N; k++) a[k] += s * x[k];
            }
            continue;
        }

        for (int i = 0; i < K; i++) {
            double *vi = basis + (size_t)i * N;
            memcpy(vi, W + (size_t)i * N, sizeof(double) * N);
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j < i; j++) {
                    double *vj = basis + (size_t)j * N;
                    double s = 0;
                    for (int k = 0; k < N; k++) s += vi[k] * vj[k];
                    for (int k = 0; k < N; k++) vi[k] -= s * vj[k];
                }
            }
            double size = 0;
            for (int k = 0; k < N; k++) size += vi[k] * vi[k];
            size = sqrt(size);
            for (int k = 0; k < N; k++) vi[k] /= size;
        }
        for (int i = 0; i < K; i++) {
            for (int a = 0; a < K; a++) {
                double s = 0;
                double *va = basis + (size_t)a * N;
                double *wi = W + (size_t)i * N;
                for (int k = 0; k < N; k++) s += va[k] * wi[k];
                v[i * K + a] = s;
            }
        }
        for (int a = 0; a < K; a++) {
            double s = 0;
            double *va = basis + (size_t)a * N;
            for (int k = 0; k < N; k++) s += va[k] * x[k];
            xin[a] = s;
        }
        int n2 = K * K;
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < K; j++) {
                double D = (1 + Q[i * K + i]) * (1 + Q[j * K + j]) - Q[i * K + j] * Q[i * K + j];
                double front = 2 / (M_PI * sqrt(D));
                small[i * K + j] = front;
                for (int a = 0; a < K; a++) {
                    for (int b = 0; b < K; b++) {
                        double val = (a == b) ? 1.0 : 0.0;
                        double *vi = v + i * K;
                        double *vj = v + j * K;
                        val -= ((1 + Q[j * K + j]) * vi[a] * vi[b] + (1 + Q[i * K + i]) * vj[a] * vj[b]
                                - Q[i * K + j] * (vi[a] * vj[b] + vj[a] * vi[b])) / D;
                        big[(i * K + a) * n2 + (j * K + b)] = front * val;
                    }
                }
            }
        }
        for (int i = 0; i < K; i++)
            for (int a = 0; a < K; a++) rhs[i * K + a] = delta[i] * xin[a];
        if (solve(big, rhs, n2)) break;
        for (int j = 0; j < K; j++) {
            double temp[64 * 64];
            memcpy(temp, small, sizeof(double) * K * K);
            double col[64];
            for (int i = 0; i < K; i++) col[i] = (i == j);
            solve(temp, col, K);
            for (int i = 0; i < K; i++) smallInv[i * K + j] = col[i];
        }
        double out[64];
        for (int i = 0; i < K; i++) {
            double s = 0;
            for (int j = 0; j < K; j++) s += smallInv[i * K + j] * delta[j];
            out[i] = s;
        }
        for (int i = 0; i < K; i++) {
            for (int k = 0; k < N; k++) {
                double inside = 0;
                for (int b = 0; b < K; b++) inside += basis[(size_t)b * N + k] * xin[b];
                double xout = x[k] - inside;
                double span = 0;
                for (int b = 0; b < K; b++) span += basis[(size_t)b * N + k] * rhs[i * K + b];
                step[(size_t)i * N + k] = f * (out[i] * xout + span);
            }
        }
        for (long k = 0; k < (long)K * N; k++) W[k] += step[k];
    }
    return 0;
}
