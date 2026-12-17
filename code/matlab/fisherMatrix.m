function A = fisherMatrix(weights)

[K, N] = size(weights);
Q = weights * weights';
A = zeros(K * N);
for i = 1:K
    for j = 1:K
        D = (1 + Q(i, i)) * (1 + Q(j, j)) - Q(i, j)^2;
        wi = weights(i, :)';
        wj = weights(j, :)';
        block = eye(N) - ((1 + Q(j, j)) * (wi * wi') + (1 + Q(i, i)) * (wj * wj') - Q(i, j) * (wi * wj' + wj * wi')) / D;
        rows = (i - 1) * N + (1:N);
        cols = (j - 1) * N + (1:N);
        A(rows, cols) = 2 / (pi * sqrt(D)) * block;
    end
end
end
