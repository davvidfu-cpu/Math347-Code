N = 200;
K = 10;
T = 1;
rateGD = 0.3;
rateNGD = 0.027;

figure;
for s = 1:3
    [a, e] = trainStudent(0, N, K, T, rateGD, 0, -1, 2500, 0, 300 + s, 0, 0, 2);
    semilogy(a, e, 'Color', [0.23 0.36 0.86]);
    hold on;
    [a, e] = trainStudent(1, N, K, T, rateNGD, 0, -1, 2500, 0, 300 + s, 1, 0, 2);
    semilogy(a, e, 'Color', [0.91 0.35 0.05]);
end
xlabel('\alpha = examples / N');
ylabel('\epsilon_g');
ylim([1e-6 2]);
legend('GD', 'NGD');
title('K = M = 10, N = 200');
saveas(gcf, 'plateau.png');
