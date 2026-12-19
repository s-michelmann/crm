
close all;
clear all;

load('../../data/E65.mat') % a struct with data & behavior

behavioralVariables = nic_output.behavioralVariables;
trialn = behavioralVariables.Trial;
trials_use = unique(trialn); % get the unique trial IDs

ROIactivities = nic_output.ROIactivities;
[T,N] = size(ROIactivities);
neural_data_all = double(ROIactivities( ismember(trialn, trials_use), :));

Datarange    = nansum(neural_data_all,2)>0;
Neurons      = nansum(neural_data_all,1)>0;
neural_data  = neural_data_all(Datarange, Neurons)';

behavioral_data = [behavioralVariables.Position(Datarange), ...
    behavioralVariables.Position_X(Datarange), ...
    behavioralVariables.Evidence(Datarange), ...
    behavioralVariables.EvidenceR(Datarange), ...
    behavioralVariables.EvidenceL(Datarange), ...
    behavioralVariables.NumberOfCues(Datarange)]';

flag1 = (behavioralVariables.Choice(Datarange) == behavioralVariables.TrialType(Datarange));% & (behavioralVariables.MazeID(Datarange) == 11);
flag2 = (behavioralVariables.Choice(Datarange) ~= behavioralVariables.TrialType(Datarange));% & (behavioralVariables.MazeID(Datarange) == 11);

X = neural_data(:,flag1);      % neural | correct trials
X = zscore(X')';
Y = behavioral_data(:, flag1); % behavior | correct trials
Y = zscore(Y')';

S = neural_data(:, flag2);      % neural | error trials
S = zscore(S')';
T = behavioral_data(:, flag2);  % behavior | error trials
T = zscore(T')';

Cxy = X*Y';
Cxx = X*X';
Cyy = Y*Y';
Dxy = S*T';

gamma = 1000;
[w_xCRM, w_yCRM, lambda3, Wxs, Wys, lambdas, corrs] = crm(Cxx, Cyy, Cxy, Dxy, gamma=gamma);
[w_xCCA, w_yCCA, lambda3, Wxs, Wys, lambdas, corrs] = crm(Cxx, Cyy, Cxy, 0*Dxy, gamma=gamma);


%% Plots
posy = behavioral_data(1,:);
posx = behavioral_data(2,:);
evi  = behavioral_data(3,:);

c = redblue(256);

figure(1),clf;

subplot(2,2,1)
X = zscore(neural_data')';
Y = zscore(behavioral_data')';
s1 = (w_xCCA'*X./sqrt(sum((w_xCCA'*X).^2)));
s2 = (w_yCCA'*Y./sqrt(sum((w_yCCA'*Y).^2)));
cca_dotproduct = s1.*s2;
%sum(s1.*s2) % is corrcoef(w_xCCA'*X, w_yCCA'*Y)
scatter(posy, abs(evi), [], cca_dotproduct, 'filled', 'MarkerFaceAlpha',0.3)
caxis([-5e-4,5e-4])
daspect([10 1 1])
ylim([0,20])
xlabel("Position [cm]")
ylabel("Total accumulated evidence")
colorbar;
title("CCA")
hold on;
plot([200, 200], [-20, 20], 'k--')

subplot(2,2,2)
t1 = (w_xCRM'*X./sqrt(sum((w_xCRM'*X).^2)));
t2 = (w_yCRM'*Y./sqrt(sum((w_yCRM'*Y).^2)));
%sum(t1.*t2) % is corrcoef(w_xCRM'*X, w_yCRM'*Y)
crm_dotproduct = t1.*t2;
scatter(posy, abs(evi), [], crm_dotproduct, 'filled', 'MarkerFaceAlpha',0.3)
ylim([0,20])
colormap(c)
caxis([-5e-4,5e-4])
daspect([10 1 1])
xlabel("Position [cm]")
ylabel("Total accumulated evidence")
colorbar;
title("CRM (unique to accumulation)")
hold on;
plot([200, 200], [-20, 20], 'k--')

[counts, edges, bin_indices] = histcounts(posy,20);

subplot(2,2,3)
% scatter(posy, cca_dotproduct, '.')
hold on;
num_bins = length(edges);
cca_medians = zeros(num_bins, 1);
err_lower = zeros(num_bins, 1);
err_upper = zeros(num_bins, 1);
for i = 1:num_bins
    bin_data = cca_dotproduct(bin_indices == i);
    if ~isempty(bin_data)
        cca_medians(i) = median(bin_data);
        ci = bootci(1000, {@median, bin_data}, 'Alpha', 0.1);
        err_lower(i) = cca_medians(i) - ci(1);
        err_upper(i) = ci(2) - cca_medians(i);
    else
        cca_medians(i) = NaN;
        err_lower(i) = NaN;
        err_upper(i) = NaN;
    end
end
errorbar(edges, cca_medians, err_lower, err_upper, 'ro-', 'LineWidth', 1.5, 'MarkerFaceColor', 'r')
xlim([0,300])
ylim([-1e-4, 4e-4])
plot([0,300],[0,0],'k--')
title("cca")
colorbar;


subplot(2,2,4)
% scatter(posy, crm_dotproduct,'.')
hold on;
num_bins = length(edges);
crm_medians = zeros(num_bins, 1);
err_lower = zeros(num_bins, 1);
err_upper = zeros(num_bins, 1);
for i = 1:num_bins
    bin_data = crm_dotproduct(bin_indices == i);
    if ~isempty(bin_data)
        crm_medians(i) = median(bin_data);
        ci = bootci(1000, {@median, bin_data}, 'Alpha', 0.1);
        err_lower(i) = crm_medians(i) - ci(1);
        err_upper(i) = ci(2) - crm_medians(i);
    else
        crm_medians(i) = NaN;
        err_lower(i) = NaN;
        err_upper(i) = NaN;
    end
end
errorbar(edges, crm_medians, err_lower, err_upper, 'ro-', 'LineWidth', 1.5, 'MarkerFaceColor', 'r')
xlim([0,300])
ylim([-1e-5, 1.5e-4])
plot([0,300],[0,0],'k--')
title("crm")
colorbar;


%% Example neural data

% figure(2)
% imagesc(neural_data(1:50,1010:1100))
% caxis([0,2.5])
% colorbar;

%% Stats - measure correlation and constraint 10x crossvalidated

k_folds = 6; % Usually, I do 10, but chosen so that not less <300 frames in test ST; i.e. ~10 seconds of 30fps imaging data.
n_boot = 1000;

n_xy = size(Y, 2);
n_st = size(T, 2);
block_size_xy = floor(n_xy / k_folds);
block_size_st = floor(n_st / k_folds);

for fold = 1:k_folds
    % Blocked test/train indices for (X, Y)
    te_start_xy = (fold - 1) * block_size_xy + 1;
    if fold < k_folds
        te_end_xy = fold * block_size_xy;
    else
        te_end_xy = n_xy;
    end
    te_idx_xy = te_start_xy:te_end_xy;
    tr_idx_xy = setdiff(1:n_xy, te_idx_xy);

    % Blocked test/train indices for (S, T)
    te_start_st = (fold - 1) * block_size_st + 1;
    if fold < k_folds
        te_end_st = fold * block_size_st;
    else
        te_end_st = n_st;
    end
    te_idx_st = te_start_st:te_end_st;
    tr_idx_st = setdiff(1:n_st, te_idx_st);

    X_tr = X(:, tr_idx_xy);
    Y_tr = Y(:, tr_idx_xy);
    S_tr = S(:, tr_idx_st);
    T_tr = T(:, tr_idx_st);

    X_te = X(:, te_idx_xy);
    Y_te = Y(:, te_idx_xy);
    S_te = S(:, te_idx_st);
    T_te = T(:, te_idx_st);

    n_tr_xy = length(tr_idx_xy);
    n_tr_st = length(tr_idx_st);

    Cxx = (X_tr * X_tr') ./ n_tr_xy;
    Cyy = (Y_tr * Y_tr') ./ n_tr_xy;
    Cxy = (X_tr * Y_tr') ./ n_tr_xy;
    Dxy = (S_tr * T_tr') ./ n_tr_st;

    [w_xCRMRidge, w_yCRMRidge, ~] = crm(Cxx, Cyy, Cxy, Dxy, gamma=gamma);
    w_x_folds{fold} = w_xCRMRidge;
    w_y_folds{fold} = w_yCRMRidge;

    % Held-out evaluation via projected canonical variates
    proj_x_te = (w_xCRMRidge' * X_te)';
    proj_y_te = (w_yCRMRidge' * Y_te)';
    proj_s_te = (w_xCRMRidge' * S_te)';
    proj_t_te = (w_yCRMRidge' * T_te)';

    c_xy = corrcoef(proj_x_te, proj_y_te);
    c_st = corrcoef(proj_s_te, proj_t_te);
    cv_corr_XY(fold) = c_xy(1, 2);
    cv_corr_ST(fold) = c_st(1, 2);
end

ci_XY = bootci(n_boot, {@mean, cv_corr_XY}, 'Alpha', 0.05);
ci_ST = bootci(n_boot, {@mean, cv_corr_ST}, 'Alpha', 0.05);

fprintf("Median held-out XY correlation: %.4f (CI %.4f, %.4f), p=%.4f\n", ...
     mean(cv_corr_XY), ci_XY(1), ci_XY(2), signrank(cv_corr_XY));
fprintf("Median held-out ST correlation: %.4f (CI %.4f, %.4f), p=%.4f\n", ...
     mean(cv_corr_ST), ci_ST(1), ci_ST(2), signrank(cv_corr_ST));
