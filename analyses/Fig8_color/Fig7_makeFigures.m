%Run PreprocessVideo.ipynb to make the matlab files.

%% Plot example frames

load(['flowershow.mat'])

%%
frameid = 1999;

frame =reshape(raw_image(frameid,:,:,:),216,216,3);
subplot(2,3,1)
frame = frame(:, :, 3:-1:1);
image(frame)
daspect([1 1 1])

subplot(2,3,2)
imagesc(l_cone(:,:,frameid))
daspect([1 1 1])
caxis([0,4])
colormap("parula")
freezeColors;
title("L - Cone")

subplot(2,3,3)
imagesc(m_cone(:,:,frameid))
daspect([1 1 1])
title("M - Cone")
colormap("parula")
freezeColors;
caxis([0,4])

subplot(2,3,5)
imagesc((l_cone(:,:,frameid)+m_cone(:,:,frameid))/2)
daspect([1 1 1])
title("L+M")
colormap("parula")
freezeColors;
caxis([0,4])

subplot(2,3,6)
c = redblue(256);
imagesc(l_cone(:,:,frameid)-m_cone(:,:,frameid))
colormap(c)
daspect([1 1 1])
title("L-M")
caxis([-0.6,0.6])

%% Plot example neuron

cell1 = tdfread("../../data/File110Ron.txt").x0x2D2;
cell2 = tdfread("../../data/File130Gn.txt").x0x2D2;
cell3 = tdfread("../../data/File258Mon.txt").x0x2D2;

dt = 1000./150; % in units ms.
shift = -3;

time_cell = (0:length(cell1)-1)*dt + 5000 + shift*6.66; %% 3 frames at 150fps latency
 
figure(1),clf;
plot(time_cell, 0 + cell1'./std(cell1), 'k')
hold on;
plot(time_cell, 1 + cell2'./std(cell2), 'k')
plot(time_cell, 2 + cell3'./std(cell3), 'k')

hold on;

l_test = reshape(mean(mean(l_cone,1),2),9750,1);
m_test = reshape(mean(mean(m_cone,1),2),9750,1);

plot((0:length(l_test)-1)*dt, l_test./std(l_test), 'r');
plot((0:length(m_test)-1)*dt, m_test./std(m_test), 'g');

xlim([54000,57000])
ylim([-10, 10])

figure(77)
scatter(l_test, m_test, 'k.')
xlim([0,2.5])
ylim([0,2.5])
xlabel("L")
ylabel("M")
daspect([1 1 1])
title(corrcoef(l_test, m_test))


%%
figure(777) % Standard regression in M

m_long_c = reshape(m_cone(33:182,33:182,:), 150*150, 9750)'; % make a bit smaller to aid with speed

X = circshift(cell3, -3)'; % latency is 3 frames; so just shift with the null around it.
X = zscore(X')';

Y = m_long_c(751:9750,:);
Y = zscore(Y)';

Cyy = (Y * Y')./9000;
Cxy = (X * Y')./9000; 
lambda_ridge = 1e-2 * trace(Cyy);

Cyy_inv = inv(Cyy + lambda_ridge * eye(size(Cyy)));

w_reg = Cyy_inv * Cxy';
w_reg = w_reg / sqrt(w_reg' * Cyy * w_reg);

[dx,dy] = meshgrid(-75:74,-75:74);
mask = sqrt(dx.^2 + dy.^2)<50;
im = reshape(w_reg(:,1),150,150);
st = std(im(mask));
c = redblue(256);

figure(3)
imagesc(im./st)
title("cell3")
colormap(c)
caxis([-10,10])
daspect([1 1 1])


%% CRM

clear("raw_image")

cell_activity1 = tdfread("../../data/File110Ron.txt").x0x2D2;
cell_activity2 = tdfread("../../data/File167Ron.txt").x0x2D2; 
cell_activity3 = tdfread("../../data/File194Ron.txt").x0x2D2;
cell_activity4 = tdfread("../../data/File270+L-Moff.txt").x0;

cell_activity5 = tdfread("../../data/File130Gn.txt").x0x2D2;
cell_activity6 = tdfread("../../data/File278Gon.txt").x0x2D2;
cell_activity7 = tdfread("../../data/File284Gon.txt").x0;
cell_activity8 = tdfread("../../data/File287Gon.txt").x0x2D2;

cell_activity9 = tdfread("../../data/File078Moff.txt").x0x2D2;
cell_activity10 = tdfread("../../data/File256Moff.txt").x0x2D2;
cell_activity11 = tdfread("../../data/File258Mon.txt").x0x2D2;
cell_activity12 = tdfread("../../data/File299Mon.txt").x0x2D2;

X_all = [cell_activity1, cell_activity2, cell_activity3, cell_activity4, cell_activity5, cell_activity6, cell_activity7, cell_activity8, cell_activity9, cell_activity10, cell_activity11, cell_activity12];

X_all = circshift(X_all, -3)';
X_all = zscore(X_all')';

m_long_c = reshape(m_cone(33:182,33:182,:), 150*150, 9750)'; % make a bit smaller to aid with speed
l_long_c = reshape(l_cone(33:182,33:182,:), 150*150, 9750)';

flag = ones(9750,1);
flag(1:750)=0;
flag = flag == 1;

Y = m_long_c(flag,:);
Y = zscore(Y)';

S = X_all;
T = l_long_c(flag,:);
T = zscore(T)';

%% CRM
tic

Cxx = X_all*X_all';
Cyy = (Y * Y')./sum(flag);
Cxy = (X_all * Y')./sum(flag); 
Dxy = (S * T')./sum(flag);

[w_xCRMRidge, w_yCRMRidge, ~] = crm(Cxx, Cyy, Cxy, Dxy, gamma=100);
toc

[dx,dy] = meshgrid(-75:74,-75:74);
mask = sqrt(dx.^2 + dy.^2)<50;
im = reshape(w_yCRMRidge(:,1),150,150);
me = mean(im(mask));
st = std(im(mask));
colorloading = (Cyy * w_yCRMRidge);
c = redblue(256);

%%
figure(1)
imagesc((im-me)./st)
title("Color weights")
colormap(c)
clim([-6,6])
colorbar;
daspect([1 1 1])

figure(2),clf;
bar([1,2,3],[mean(w_xCRMRidge(1:4,1)), mean(w_xCRMRidge(9:12,1)), mean(w_xCRMRidge(5:8,1))])
hold on;
scatter([1,1,1,1], w_xCRMRidge(1:4,1))
scatter([3,3,3,3], w_xCRMRidge(5:8,1))
scatter([2,2,2,2], w_xCRMRidge(9:12,1))
ylabel("CRM weight on cells")

figure(3)
imagesc(reshape(colorloading,150,150))
title("loading")
colorbar;
daspect([1 1 1])
clim([0,0.8])

 % pairwise t
[h, p] = ttest2(w_xCRMRidge(1:4,1), w_xCRMRidge(5:8,1))
[h, p] = ttest(w_xCRMRidge(9:12,1))


% Run one-way ANOVA (requires Statistics and Machine Learning Toolbox)
Y = [w_xCRMRidge(1:4, 1), w_xCRMRidge(9:12, 1), w_xCRMRidge(5:8, 1)];
[p, tbl, stats] = anova1(Y);

%% Crossvalidation
% 10-fold split across the frames
n_samples = size(Y, 2); % 
k_folds = 10;
block_size = floor(n_samples / k_folds); % 900 per fold

cv_corr_XY = zeros(k_folds, 1);
cv_corr_ST = zeros(k_folds, 1);
w_x_folds = cell(k_folds, 1);
w_y_folds = cell(k_folds, 1);

for fold = 1:k_folds
    disp(fold)
    te_start = (fold - 1) * block_size + 1;
    if fold < k_folds
        te_end = fold * block_size;
    else
        te_end = n_samples;
    end
    te_idx = te_start:te_end;
    tr_idx = setdiff(1:n_samples, te_idx);

    X_tr = X_all(:, tr_idx);
    Y_tr = Y(:, tr_idx);
    S_tr = S(:, tr_idx);
    T_tr = T(:, tr_idx);

    X_te = X_all(:, te_idx);
    Y_te = Y(:, te_idx);
    S_te = S(:, te_idx);
    T_te = T(:, te_idx);

    n_tr = numel(tr_idx);
    Cxx = (X_tr * X_tr') ./ n_tr;
    Cyy = (Y_tr * Y_tr') ./ n_tr;
    Cxy = (X_tr * Y_tr') ./ n_tr;
    Dxy = (S_tr * T_tr') ./ n_tr;

    [w_xCRMRidge, w_yCRMRidge, ~] = crm(Cxx, Cyy, Cxy, Dxy, gamma=1000);
    w_x_folds{fold} = w_xCRMRidge;
    w_y_folds{fold} = w_yCRMRidge;

    % Held-out evaluation via projected canonical variates
    proj_x_te = (w_xCRMRidge' * X_te)';
    proj_y_te = (w_yCRMRidge' * Y_te)';
    proj_s_te = (w_xCRMRidge' * S_te)';
    proj_t_te = (w_yCRMRidge' * T_te)';

    c_xy = corr(proj_x_te, proj_y_te);
    c_st = corr(proj_s_te, proj_t_te);
    cv_corr_XY(fold) = c_xy(1, 1);
    cv_corr_ST(fold) = c_st(1, 1);
    disp([fold, c_xy])
end

n_boot = 1000;
median_XY = median(cv_corr_XY);
median_ST = median(cv_corr_ST);
ci_XY = bootci(n_boot, {@median, cv_corr_XY}, 'Alpha', 0.05);
ci_ST = bootci(n_boot, {@median, cv_corr_ST}, 'Alpha', 0.05);

fprintf("Median held-out XY correlation: %.4f (CI %.4f, %.4f), p=%.4f\n", median_XY, ci_XY(1), ci_XY(2), signrank(cv_corr_XY));
fprintf("Median held-out ST correlation: %.4f (CI %.4f, %.4f), p=%.4f\n", median_ST, ci_ST(1), ci_ST(2), signrank(median_ST));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Best gamma?
% close all;

gammas = [0.0001, 0.01, 1, 10, 100, 1000, 10000, 1000000];

n_gammas = length(gammas);
n_boot = 1000; % Number of bootstrap samples

% Preallocate arrays for plotting
log_g = log10(gammas);
mean_XY = zeros(1, n_gammas);
ci_XY   = zeros(2, n_gammas);

mean_ST = zeros(1, n_gammas);
ci_ST   = zeros(2, n_gammas);

for i = 1:n_gammas
    name = ['gamma' num2str(gammas(i)) '.mat'];
    load(name, 'cv_corr_XY', 'cv_corr_ST');
    
    cv_corr_XY = cv_corr_XY(:);
    cv_corr_ST = cv_corr_ST(:);

    mean_XY(i) = median(cv_corr_XY);
    mean_ST(i) = median(cv_corr_ST);
    
    ci_XY(:, i) = bootci(n_boot, {@median, cv_corr_XY}, 'Alpha', 0.32);
    ci_ST(:, i) = bootci(n_boot, {@median, cv_corr_ST}, 'Alpha', 0.32);
end

figure(4),clf,hold on;
errorbar(log_g, mean_XY, mean_XY - ci_XY(1, :), ci_XY(2, :) - mean_XY, 'bo-', 'LineWidth', 1.5, 'CapSize', 8, 'DisplayName', 'XY');
errorbar(log_g, mean_ST, mean_ST - ci_ST(1, :), ci_ST(2, :) - mean_ST, 'ro-', 'LineWidth', 1.5, 'CapSize', 8, 'DisplayName', 'ST');
plot([-6, 6], [0, 0], 'k--', 'HandleVisibility', 'off');
xlabel('log_{10}(\gamma)');
ylabel('10x Cross-validated Correlation; 68% CI');
legend('Location', 'best');
xlim([-5,7])
ylim([-0.3,0.3])