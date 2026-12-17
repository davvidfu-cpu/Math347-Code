N = 200;
T = 1;
Ks = [2 3 4 5 6 8 10];
rateGD = [1.6511 1.2 0.7429 0.5122 0.5292 0.4 0.3];
rateNGD = [0.1687 0.105 0.0844 0.0756 0.0525 0.0295 0.027];
seeds = 6;

timeGD = zeros(length(Ks), seeds);
timeNGD = zeros(length(Ks), seeds);
for k = 1:length(Ks)
    K = Ks(k);
    goal = 1e-4 * K;
    for s = 1:seeds
        [a, e] = trainStudent(0, N, K, T, rateGD(k), 0, -1, 8000, 0, 200 + s, 0, goal, 0.5);
        timeGD(k, s) = timeToReach(a, e, goal);
        [a, e] = trainStudent(1, N, K, T, rateNGD(k), 0, -1, 8000, 0, 200 + s, 1, goal, 0.5);
        timeNGD(k, s) = timeToReach(a, e, goal);
    end
    fprintf('K = %d   GD %.0f   NGD %.0f\n', K, median(timeGD(k, :)), median(timeNGD(k, :)));
end

midGD = median(timeGD, 2);
midNGD = median(timeNGD, 2);
lineGD = polyfit(log(Ks'), log(midGD), 1);
lineNGD = polyfit(log(Ks'), log(midNGD), 1);
fprintf('fitted slope: GD %.2f, NGD %.2f\n', lineGD(1), lineNGD(1));

figure;
loglog(Ks, midGD, 'o', 'Color', [0.23 0.36 0.86]);
hold on;
loglog(Ks, midNGD, 'o', 'Color', [0.91 0.35 0.05]);
loglog(Ks, exp(polyval(lineGD, log(Ks))), '--', 'Color', [0.23 0.36 0.86]);
loglog(Ks, exp(polyval(lineNGD, log(Ks))), '--', 'Color', [0.91 0.35 0.05]);
xlabel('hidden units K');
ylabel('\alpha to reach \epsilon_g = 10^{-4} K');
legend('GD', 'NGD');
saveas(gcf, 'scaling.png');
