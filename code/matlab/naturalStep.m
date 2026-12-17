function step = naturalStep(weights, Q, delta, x)

K = size(weights, 1);
[basis, ~] = qr(weights', 0);
v = basis' * weights';
xIn = basis' * x;
xOut = x - basis * xIn;

big = zeros(K * K);
small = zeros(K);
for i = 1:K
    for j = 1:K
        D = (1 + Q(i, i)) * (1 + Q(j, j)) - Q(i, j)^2;
        a = 2 / (pi * sqrt(D));
        small(i, j) = a;
        vi = v(:, i);
        vj = v(:, j);
        block = eye(K) - ((1 + Q(j, j)) * (vi * vi') + (1 + Q(i, i)) * (vj * vj') - Q(i, j) * (vi * vj' + vj * vi')) / D;
        rows = (i - 1) * K + (1:K);
        cols = (j - 1) * K + (1:K);
        big(rows, cols) = a * block;
    end
end

inside = reshape(big \ kron(delta, xIn), K, K);
outside = small \ delta;
step = outside * xOut' + (basis * inside)';
end
