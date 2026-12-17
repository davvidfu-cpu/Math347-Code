A = diag([2 20]);
x = [10; 1];
path = x';
for k = 1:80
    d = -A * x;
    a = (d' * d) / (d' * A * d);
    x = x + a * d;
    path = [path; x'];
end

f = @(p) 0.5 * p * A * p';
start = f(path(1, :));
for k = 1:size(path, 1)
    if f(path(k, :)) < 1e-6 * start
        fprintf('steepest descent needs %d iterations to reduce f by 1e-6\n', k - 1);
        break
    end
end

x = [10; 1];
xnew = x - A \ (A * x);
fprintf('one preconditioned step lands at (%g, %g)\n', xnew(1), xnew(2));

[X, Y] = meshgrid(linspace(-11, 11, 300), linspace(-1.6, 1.6, 300));
Z = X.^2 + 10 * Y.^2;
levels = logspace(log10(0.05), log10(130), 12);
figure;
subplot(1, 2, 1);
contour(X, Y, Z, levels, 'LineColor', [0.55 0.55 0.55]);
hold on;
plot(path(1:12, 1), path(1:12, 2), '-o', 'Color', [0.23 0.36 0.86], 'MarkerSize', 3);
plot(0, 0, 'k*');
title('Steepest descent');
xlabel('x_1');
ylabel('x_2');
subplot(1, 2, 2);
contour(X, Y, Z, levels, 'LineColor', [0.55 0.55 0.55]);
hold on;
plot([10 0], [1 0], '-o', 'Color', [0.91 0.35 0.05], 'MarkerSize', 3);
plot(0, 0, 'k*');
title('Step along -M^{-1} grad f');
xlabel('x_1');
saveas(gcf, 'zigzag.png');
