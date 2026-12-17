N = 200;
T = 1;
noise = 0.1;
startAnneal = 600;
seeds = 8;
Ks = [2 3];
rateGD = [1.6511 1.2];
rateNGD = [0.1687 0.105];

for k = 1:2
    K = Ks(k);
    for c = [0.5 1 2]
        val = zeros(seeds, 1);
        for s = 1:seeds
            [a, e] = trainStudent(1, N, K, T, rateNGD(k), c, startAnneal, 6000, noise, 500 + s, 1, 0, 100);
            shifted = a - startAnneal + c / rateNGD(k);
            late = a >= 4000;
            val(s) = mean(shifted(late) .* e(late)) / noise^2;
        end
        fprintf('K = %d  NGD  c = %.1f   alpha*eg/sigma^2 = %.3f   (K/2 = %.1f)\n', K, c, mean(val), K / 2);
    end
    for c = [0.5 1 2 4 8 11 16 22 32 64]
        val = zeros(seeds, 1);
        for s = 1:seeds
            [a, e] = trainStudent(0, N, K, T, rateGD(k), c, startAnneal, 6000, noise, 500 + s, 0, 0, 100);
            shifted = a - startAnneal + c / rateGD(k);
            late = a >= 4000;
            val(s) = mean(shifted(late) .* e(late)) / noise^2;
        end
        fprintf('K = %d  GD   c = %.1f   alpha*eg/sigma^2 = %.3f\n', K, c, mean(val));
    end
end
