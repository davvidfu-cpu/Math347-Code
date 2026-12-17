rng(0);
N = 6;
K = 2;
weights = 0.7 * randn(K, N);
A = fisherMatrix(weights);

S = 2e5;
X = randn(S, N);
H = X * weights';
slope = sqrt(2 / pi) * exp(-H.^2 / 2);
Aguess = zeros(K * N);
for i = 1:K
    for j = 1:K
        w = slope(:, i) .* slope(:, j);
        rows = (i - 1) * N + (1:N);
        cols = (j - 1) * N + (1:N);
        Aguess(rows, cols) = (X .* w)' * X / S;
    end
end
fprintf('Eq. 3 vs Monte Carlo, max difference: %.4f (largest entry %.4f)\n', max(abs(A(:) - Aguess(:))), max(abs(A(:))));

N = 30;
K = 3;
weights = 0.5 * randn(K, N);
x = randn(N, 1);
delta = randn(K, 1);
fast = naturalStep(weights, weights * weights', delta, x);
slow = reshape(fisherMatrix(weights) \ kron(delta, x), N, K)';
fprintf('fast NGD step vs direct solve, relative difference: %.2e\n', max(abs(fast(:) - slow(:))) / max(abs(slow(:))));
