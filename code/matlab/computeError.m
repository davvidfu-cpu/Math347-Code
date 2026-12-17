function e = computeError(Q, R, T)

K = size(Q, 1);
M = size(R, 2);
e = 0;
for i = 1:K
    for k = 1:K
        e = e + asin(Q(i, k) / sqrt((1 + Q(i, i)) * (1 + Q(k, k))));
    end
end
e = e + M * asin(T / (1 + T));
for i = 1:K
    for n = 1:M
        e = e - 2 * asin(R(i, n) / sqrt((1 + Q(i, i)) * (1 + T)));
    end
end
e = e / pi;
end
