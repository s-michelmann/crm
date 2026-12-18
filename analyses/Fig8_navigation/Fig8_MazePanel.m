%% Compare CRM and Partial CCA Methods on Neurophysiology Data
% Data citation: https://www.jneurosci.org/content/45/10/e1241242025 (Rosenblum et al., 2025)

clearvars;
close all;

%% 1. Configuration & Parameters
cfg.dataDir          = '../../data/';
cfg.fs               = 2000;      % Sampling rate [Hz]
cfg.nfft             = 1024;      % FFT length
cfg.windowLen        = 2000;      % Spectrogram window length (1 s chunks)
cfg.overlapLen       = floor(cfg.windowLen / 2);
cfg.maxFreqHz        = 100;       % Frequency cutoff [Hz]

% Confound / CRM parameters
cfg.confoundCenterHz = 60;        % Center frequency of line noise [Hz]
cfg.confoundSigmaHz  = 2;         % Bandwidth (sigma) of Gaussian filter [Hz]
cfg.crmGamma         = 0.01;      % CRM regularization parameter
cfg.crmSparsity      = 0.4;       % CRM sparsity parameter

% Notch filter parameters
cfg.notchLowHz       = 59.5;
cfg.notchHighHz      = 60.5;
cfg.notchOrder       = 2;

% Cross-validation parameters
cfg.numFolds         = 10;

%% 2. Load Raw Data & Behavior (Single Pass)
rawHpc = loadAndZscore(fullfile(cfg.dataDir, 'HPC_blue.mat'));
rawPfc = loadAndZscore(fullfile(cfg.dataDir, 'PFC_black.mat'));

behaviorData = load(fullfile(cfg.dataDir, 'VT1.mat'));
behaviorTimeSec = (behaviorData.TimeStamps' - min(behaviorData.TimeStamps)) * 1e-6;

%% 3. Preprocessing: Generate Spectrograms for Each Method
% --- A. Raw Spectrograms (for CRM) ---
[specHpcRaw, freqs, specTimeSec] = computeLogSpectrogram(rawHpc, cfg);
[specPfcRaw, ~, ~]               = computeLogSpectrogram(rawPfc, cfg);

% Align behavior positions to spectrogram time bins
[posX, posY] = alignBehaviorToSpectrogram(behaviorTimeSec, ...
    behaviorData.ExtractedX, behaviorData.ExtractedY, specTimeSec);

% Gaussian frequency filter matrix for the 60 Hz confound
confoundFilter = exp(-((freqs - cfg.confoundCenterHz).^2) ./ (2 * cfg.confoundSigmaHz^2));

% --- B. pCCA #1: Sin/Cos Linear Regression Residuals ---
timeVecRaw = (0:length(rawHpc)-1)' / cfg.fs;
sinCosDesign = [cos(2*pi*cfg.confoundCenterHz*timeVecRaw), ...
                sin(2*pi*cfg.confoundCenterHz*timeVecRaw)];

rawHpcSinCos = rawHpc - sinCosDesign * (sinCosDesign \ rawHpc);
rawPfcSinCos = rawPfc - sinCosDesign * (sinCosDesign \ rawPfc);

[specHpcSinCos, ~, ~] = computeLogSpectrogram(rawHpcSinCos, cfg);
[specPfcSinCos, ~, ~] = computeLogSpectrogram(rawPfcSinCos, cfg);

% --- C. pCCA #2: Zero-Phase IIR Notch Filter ---
notchFilter = designfilt('bandstopiir', ...
    'FilterOrder', cfg.notchOrder, ...
    'HalfPowerFrequency1', cfg.notchLowHz, ...
    'HalfPowerFrequency2', cfg.notchHighHz, ...
    'DesignMethod', 'butter', ...
    'SampleRate', cfg.fs);

rawHpcNotch = filtfilt(notchFilter, rawHpc);
rawPfcNotch = filtfilt(notchFilter, rawPfc);

[specHpcNotch, ~, ~] = computeLogSpectrogram(rawHpcNotch, cfg);
[specPfcNotch, ~, ~] = computeLogSpectrogram(rawPfcNotch, cfg);

%% 4. Fit Models on Full Dataset
% CRM
[covXX_crm, covYY_crm, covXY_crm, covDxy_crm] = computeCovariances(specHpcRaw, specPfcRaw, confoundFilter);
[wHpcCRM, wPfcCRM, ~] = crm(covXX_crm, covYY_crm, covXY_crm, covDxy_crm, ...
    gamma=cfg.crmGamma, sparsity=cfg.crmSparsity);

% pCCA #1 (Sin/Cos Regression)
[covXX_sc, covYY_sc, covXY_sc, ~] = computeCovariances(specHpcSinCos, specPfcSinCos, confoundFilter);
[wHpcSinCos, wPfcSinCos, ~] = crm(covXX_sc, covYY_sc, covXY_sc, 0 * covDxy_crm);

% pCCA #2 (Zero-Phase IIR Notch)
[covXX_n, covYY_n, covXY_n, ~] = computeCovariances(specHpcNotch, specPfcNotch, confoundFilter);
[wHpcNotch, wPfcNotch, ~] = crm(covXX_n, covYY_n, covXY_n, 0 * covDxy_crm);

%% 5. 10-Fold Blocked Cross-Validation (Signed Signal & Confound Correlations)
numTimeBins = size(specHpcRaw, 2);
% Contiguous 10% blocks across time to account for autocorrelation
foldIndices = ceil((1:numTimeBins) * cfg.numFolds / numTimeBins);

cvResults = struct();
cvResults.crm    = runCrossValidation(specHpcRaw,    specPfcRaw,    specHpcRaw, specPfcRaw, confoundFilter, foldIndices, 'crm', cfg);
cvResults.sinCos = runCrossValidation(specHpcSinCos, specPfcSinCos, specHpcRaw, specPfcRaw, confoundFilter, foldIndices, 'cca', cfg);
cvResults.notch  = runCrossValidation(specHpcNotch,  specPfcNotch,  specHpcRaw, specPfcRaw, confoundFilter, foldIndices, 'cca', cfg);

% Display CV Text Output
fprintf('\n=== 10-Fold Blocked Cross-Validation Results (Signed Test-Set Correlations) ===\n');
fprintf('%-22s | %-22s | %-22s\n', 'Method', 'Signal Corr (mean±SD)', 'Confound Corr (mean±SD)');
fprintf('%s\n', repmat('-', 1, 72));
printCvRow('CRM',                cvResults.crm);
printCvRow('pCCA (Sin/Cos Reg)', cvResults.sinCos);
printCvRow('pCCA (IIR Notch)',   cvResults.notch);
fprintf('\n');

%% 6. Visualization
plotResults(freqs, specTimeSec, specHpcRaw, specPfcRaw, specHpcSinCos, specHpcNotch, ...
    posX, posY, wHpcCRM, wPfcCRM, wHpcSinCos, wPfcSinCos, wHpcNotch, wPfcNotch);


%% ========================================================================
%  Helper Functions
%  ========================================================================

function signalZ = loadAndZscore(filePath)
    % Loads neurophysiology .mat file containing 'Samples' and z-scores it.
    data = load(filePath);
    raw = data.Samples(:);
    signalZ = (raw - mean(raw)) ./ std(raw);
end

function [logSpecZ, freqsOut, timeOut] = computeLogSpectrogram(signal, cfg)
    % Computes log-power spectrogram, crops below maxFreqHz, and z-scores across time.
    [s, f, timeOut] = spectrogram(signal, hamming(cfg.windowLen, 'periodic'), ...
        cfg.overlapLen, cfg.nfft, cfg.fs);
    
    freqMask = f < cfg.maxFreqHz;
    freqsOut = f(freqMask);
    
    logPower = log(abs(s(freqMask, :)).^2);
    logSpecZ = (logPower - mean(logPower, 2)) ./ std(logPower, 0, 2);
end

function [posX, posY] = alignBehaviorToSpectrogram(behaviorTime, rawX, rawY, specTime)
    % Finds nearest behavioral position sample for each spectrogram time bin.
    numBins = length(specTime);
    posX = zeros(1, numBins);
    posY = zeros(1, numBins);
    for i = 1:numBins
        [~, idx] = min((behaviorTime - specTime(i)).^2);
        posX(i) = rawX(idx);
        posY(i) = rawY(idx);
    end
end

function [covXX, covYY, covXY, covDxy] = computeCovariances(X, Y, confoundFilter)
    % Computes covariance matrices Cxx, Cyy, Cxy, and band-passed confound Dxy.
    numSamples = size(X, 2);
    covXX = (X * X') / (numSamples - 1);
    covYY = (Y * Y') / (numSamples - 1);
    covXY = (X * Y') / (numSamples - 1);
    
    confoundX = confoundFilter .* X;
    confoundY = confoundFilter .* Y;
    covDxy = (confoundY * confoundX') / (numSamples - 1);
end

function stats = runCrossValidation(X_in, Y_in, X_raw, Y_raw, confoundFilter, foldIndices, methodType, cfg)
    % Evaluates signed out-of-sample weight correlations on both signal and 60 Hz confound.
    numFolds = max(foldIndices);
    sigCorr  = zeros(numFolds, 1);
    confCorr = zeros(numFolds, 1);
    
    % Pre-compute 60 Hz band-passed raw spectrograms for confound evaluation
    X_confound = confoundFilter .* X_raw;
    Y_confound = confoundFilter .* Y_raw;
    
    for k = 1:numFolds
        testMask  = (foldIndices == k);
        trainMask = ~testMask;
        
        % Training covariances
        [Cxx, Cyy, Cxy, Dxy] = computeCovariances(X_in(:, trainMask), Y_in(:, trainMask), confoundFilter);
        
        % Fit weights on training fold
        if strcmp(methodType, 'crm')
            [wX, wY, ~] = crm(Cxx, Cyy, Cxy, Dxy, ...
                gamma=cfg.crmGamma, sparsity=cfg.crmSparsity);
        else
            [wX, wY, ~] = crm(Cxx, Cyy, Cxy, 0 * Dxy);
        end
        
        % Out-of-sample signed signal correlation
        projX_sig = X_in(:, testMask)' * wX;
        projY_sig = Y_in(:, testMask)' * wY;
        sigCorr(k) = corr(projX_sig, projY_sig);
        
        % Out-of-sample signed confound correlation (weights applied to 60 Hz band-passed raw data)
        projX_conf = X_confound(:, testMask)' * wX;
        projY_conf = Y_confound(:, testMask)' * wY;
        confCorr(k) = corr(projX_conf, projY_conf);
    end
    
    stats.sigMean  = nanmean(sigCorr);
    stats.sigStd   = nanstd(sigCorr);
    stats.confMean = nanmean(confCorr);
    stats.confStd  = nanstd(confCorr);
end

function printCvRow(label, stats)
    fprintf('%-22s | %+0.4f ± %0.4f       | %+0.4f ± %0.4f\n', ...
        label, stats.sigMean, stats.sigStd, stats.confMean, stats.confStd);
end

function smoothed = smoothSpatial(coords, values, kNeighbors)
    % K-nearest neighbor spatial smoothing of component values in maze coordinates.
    numPts = size(coords, 1);
    smoothed = zeros(numPts, 1);
    for i = 1:numPts
        dists = sqrt(sum((coords - coords(i, :)).^2, 2));
        [~, idxMin] = sort(dists, 'ascend');
        smoothed(i) = mean(values(idxMin(1:kNeighbors)));
    end
end

function plotMazeProjection(posX, posY, projection, labelText)
    smoothed = smoothSpatial([posX; posY]', projection, 10);
    smoothed = (smoothed - mean(smoothed)) ./ std(smoothed);
    scatter(posX, posY, 100, smoothed, '.');
    clim([-2.5, 2.5]); xlim([180, 680]); ylim([40, 450]);
    xlabel('X position in the maze'); ylabel('Y position in the maze');
    cb = colorbar; cb.Label.String = labelText;
    set(gca, 'TickDir', 'out');
end

function plotResults(freqs, specTime, specHpcRaw, specPfcRaw, specHpcSinCos, specHpcNotch, ...
    posX, posY, wHpcCRM, wPfcCRM, wHpcSinCos, wPfcSinCos, wHpcNotch, wPfcNotch)

    colHpc = "#7678ed";
    colPfc = "#f35b04";
    timeWin = [2100, 2150]; % 50 s window in spectrogram time [s]
    winMask = (specTime >= timeWin(1)) & (specTime <= timeWin(2));
    
    figure(1); clf;
    
    % Row 1, Cols 1-2: Raw spectrograms
    subplot(4,2,1);
    imagesc(specTime, freqs, specHpcRaw); axis xy;
    cb = colorbar; cb.Label.String = 'log(Power)';
    clim([-10, 20]);
    title('Raw Spectrogram: HPC');
    xlabel('Time [s]'); ylabel('Frequency [Hz]');
    set(gca, 'TickDir', 'out');
    
    subplot(4,2,2);
    imagesc(specTime, freqs, specPfcRaw); axis xy;
    cb = colorbar; cb.Label.String = 'log(Power)';
    clim([-10, 20]);
    title('Raw Spectrogram: mPFC');
    xlabel('Time [s]'); ylabel('Frequency [Hz]');
    set(gca, 'TickDir', 'out');
    
    % Row 1, Cols 3-4: CRM weights & maze projection
    subplot(4,2,3);
    plot(freqs, wHpcCRM ./ std(wHpcCRM), '-', 'Color', colHpc); hold on;
    plot(freqs, wPfcCRM ./ std(wPfcCRM), '-', 'Color', colPfc);
    yline(0, 'k--');
    xlim([0, 100]); ylim([-8, 7]);
    xlabel('Frequency [Hz]'); ylabel('CRM weight');
    legend('HPC', 'mPFC', 'Location', 'northeast');
    set(gca, 'TickDir', 'out', 'Box', 'off');
    
    subplot(4,2,4);
    plotMazeProjection(posX, posY, specHpcRaw' * wHpcCRM, 'HPC CRM (z-scored)');
    
    % Row 2, Cols 1-2: Sin/cos pCCA weights & maze projection
    subplot(4,2,5);
    plot(freqs, wHpcSinCos ./ std(wHpcSinCos), '-', 'Color', colHpc); hold on;
    plot(freqs, wPfcSinCos ./ std(wPfcSinCos), '-', 'Color', colPfc);
    yline(0, 'k--');
    xlim([0, 100]);
    xlabel('Frequency [Hz]'); ylabel('pCCA sin/cos weight');
    set(gca, 'TickDir', 'out', 'Box', 'off');
    
    subplot(4,2,6);
    plotMazeProjection(posX, posY, specHpcSinCos' * wHpcSinCos, 'HPC pCCA sin/cos (z-scored)');
    
    % Row 2, Cols 3-4: Notch pCCA weights & maze projection (with 50 s component overlay in col 8 title/tooltip)
    subplot(4,2,7);
    plot(freqs, wHpcNotch ./ std(wHpcNotch), '-', 'Color', colHpc); hold on;
    plot(freqs, wPfcNotch ./ std(wPfcNotch), '-', 'Color', colPfc);
    yline(0, 'k--');
    xlim([0, 100]);
    xlabel('Frequency [Hz]'); ylabel('pCCA notch weight');
    set(gca, 'TickDir', 'out', 'Box', 'off');
    
    subplot(4,2,8);
    plotMazeProjection(posX, posY, specHpcNotch' * wHpcNotch, 'HPC pCCA notch (z-scored)');
    
    % 50 s component time-series figure for CRM vs CCA in the same window
    figure(2); clf;
    crmComp = zscore(specHpcRaw' * wHpcCRM);
    ccaComp = zscore(specHpcSinCos' * wHpcSinCos);
    plot(specTime(winMask), crmComp(winMask), '-', 'Color', colHpc, 'DisplayName', 'CRM'); hold on;
    plot(specTime(winMask), ccaComp(winMask), '-', 'Color', colPfc, 'DisplayName', 'pCCA (sin/cos)');
    yline(0, 'k--');
    xlim(timeWin);
    xlabel('Time [s]'); ylabel('Component (z-scored)');
    title('50 s Window: CRM vs. pCCA Components');
    legend('Location', 'best');
    set(gca, 'TickDir', 'out', 'Box', 'off');
end