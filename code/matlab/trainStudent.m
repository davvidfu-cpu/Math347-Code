function [alphas, errors] = trainStudent(useNGD, N, K, T, rate0, c, startAnneal, maxAlpha, noise, seed, warm, stopError, every)

rng(seed);
weights = zeros(K, N);
for i = 1:K
    q = 0.5 * rand;
    need = max(q - 1e-6 / T, 1e-6);
    spots = (K + i):K:N;
    w = randn(1, length(spots));
    weights(i, spots) = w * sqrt(need / sum(w.^2));
    weights(i, i) = 1e-3 / sqrt(T);
end

steps = round(maxAlpha * N);
alphas = [];
errors = [];
nextSave = 0;

for mu = 0:steps
    alpha = mu / N;
    Q = weights * weights';
    R = weights(:, 1:K) * sqrt(T);
    if alpha >= nextSave - 1e-12
        e = computeError(Q, R, T);
        alphas(end + 1) = alpha;
        errors(end + 1) = e;
        nextSave = nextSave + every;
        if ~isfinite(e) || e < stopError
            break
        end
    end
    if mu == steps
        break
    end

    x = randn(N, 1);
    h = weights * x;
    teacher = sum(erf(sqrt(T) * x(1:K) / sqrt(2)));
    student = sum(erf(h / sqrt(2)));
    miss = teacher - student + noise * randn;
    delta = sqrt(2 / pi) * exp(-h.^2 / 2) * miss;

    rate = rate0;
    if startAnneal >= 0 && alpha > startAnneal
        rate = c / (alpha - startAnneal + c / rate0);
    end

    if useNGD == 0 || alpha < warm
        weights = weights + (rate / N) * delta * x';
    else
        weights = weights + (rate / N) * naturalStep(weights, Q, delta, x);
    end
end
end
