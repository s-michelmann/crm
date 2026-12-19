function [scene, mosaicInfo] = scene_reconstruct(raw_image_all)
% SCENE_RECONSTRUCT Reconstructs a wider scene from handheld jittering
% frames sampling a relatively static scene with a tapered gray surround.
%
%   4.6 deg corresponds to 216 pixels -> degPerPixel = 4.6 / 216.

if nargin < 1 || isempty(raw_image_all)
    raw_image_all = load('flowershow.mat', 'raw_image');
end
raw_image = raw_image_all.raw_image(751:800, :, :, :); % cut out gray frames

opts.fovDeg = 4.6;
opts.padFactor = 3;
opts.maxShiftPx = 45;          % max offset from scene reference (px)
opts.devignetteStrength = 0.7; % 0 = none, 1 = full radial gain compensation
opts.refinePasses = 2;         % iterative passes against the reconstructed scene

% Convert [N, H, W, C] uint8 -> [H, W, C, N] double in [0, 1]
framesColor = double(permute(raw_image, [2, 3, 4, 1])) / 255.0;
[H, W, numChannels, numFrames] = size(framesColor);
degPerPixel = opts.fovDeg / W;

% 1. Estimate surround gray value and radial vignette / visibility mask
grayBg = estimateSurroundGray(framesColor);
grayBgScalar = mean(grayBg(:));
[vigMask, radialGain] = estimateRadialVignette(framesColor, grayBg, opts.devignetteStrength);

% Precompute de-vignetted color frames and 2D structural frames
framesDeVig = zeros(H, W, numChannels, numFrames, 'double');
framesStruct = zeros(H, W, numFrames, 'double');

for k = 1:numFrames
    fc = framesColor(:, :, :, k);
    fcCorr = grayBg + (fc - grayBg) .* radialGain;
    fcCorr = min(max(fcCorr, 0), 1);
    framesDeVig(:, :, :, k) = fcCorr;

    g2d = rgb2gray(fcCorr) - grayBgScalar;
    [gx, gy] = gradient(g2d);
    gradMag = hypot(gx, gy);

    sImg = (0.7 * g2d + 0.3 * gradMag) .* vigMask;
    sImg = sImg - mean(sImg(:));
    framesStruct(:, :, k) = sImg;
end

% 2. Initial frame-to-frame shifts to seed camera positions
dxStep = zeros(numFrames, 1);
dyStep = zeros(numFrames, 1);
for k = 2:numFrames
    [dy, dx] = estimateShiftXCorrPadded(framesStruct(:, :, k-1), framesStruct(:, :, k), 25);
    dxStep(k) = dx;
    dyStep(k) = dy;
end

% Clean obvious single-frame outlier spikes
medDx = movmedian(dxStep(2:end), 5);
medDy = movmedian(dyStep(2:end), 5);
badIdx = find(hypot(dxStep(2:end) - medDx, dyStep(2:end) - medDy) > 6) + 1;
for idx = badIdx'
    dxStep(idx) = medDx(idx - 1);
    dyStep(idx) = medDy(idx - 1);
end

camX = -cumsum(dxStep);
camY = -cumsum(dyStep);
camX = camX - median(camX);
camY = camY - median(camY);

% 3. Allocate scene canvas
canvasH = round(opts.padFactor * H);
canvasW = round(opts.padFactor * W);
baseTop  = round((canvasH - H) / 2) + 1;
baseLeft = round((canvasW - W) / 2) + 1;

% Initial build using seeded offsets
[scene, weightSum, hitCountRaw] = splatScene( ...
    framesDeVig, vigMask, grayBg, camX, camY, canvasH, canvasW, baseTop, baseLeft);

% 4. Align each jittering frame directly to the current 2D scene
for pass = 1:opts.refinePasses
    sceneGray2D = rgb2gray(scene) - grayBgScalar;
    [sgx, sgy] = gradient(sceneGray2D);
    sceneStruct = 0.7 * sceneGray2D + 0.3 * hypot(sgx, sgy);

    for k = 1:numFrames
        estTop  = round(baseTop  + camY(k));
        estLeft = round(baseLeft + camX(k));

        r0 = estTop;
        c0 = estLeft;
        r1 = r0 + H - 1;
        c1 = c0 + W - 1;

        if r0 >= 1 && r1 <= canvasH && c0 >= 1 && c1 <= canvasW
            refPatch = sceneStruct(r0:r1, c0:c1) .* vigMask;
            refPatch = refPatch - mean(refPatch(:));
            curPatch = framesStruct(:, :, k);

            [dyRef, dxRef] = estimateShiftXCorrPadded(refPatch, curPatch, opts.maxShiftPx);

            newLeft = (estLeft + dxRef) - (baseLeft - 1);
            newTop  = (estTop  + dyRef) - (baseTop  - 1);
            camX(k) = newLeft - 1;
            camY(k) = newTop  - 1;
        end
    end

    camX = camX - median(camX);
    camY = camY - median(camY);

    [scene, weightSum, hitCountRaw] = splatScene( ...
        framesDeVig, vigMask, grayBg, camX, camY, canvasH, canvasW, baseTop, baseLeft);
end

dxStep = [0; -diff(camX)];
dyStep = [0; -diff(camY)];

% 5. Crop outer border while keeping a small margin
[rowHasData, colHasData] = find(hitCountRaw > 0);
if ~isempty(rowHasData)
    rMin = max(1, min(rowHasData) - 5);
    rMax = min(canvasH, max(rowHasData) + 5);
    cMin = max(1, min(colHasData) - 5);
    cMax = min(canvasW, max(colHasData) + 5);
    sceneCropped = scene(rMin:rMax, cMin:cMax, :);
    hitCountCropped = hitCountRaw(rMin:rMax, cMin:cMax);
else
    sceneCropped = scene;
    hitCountCropped = hitCountRaw;
end

scene = min(max(sceneCropped, 0), 1);

figure('Name', 'Reconstructed Scene');
imshow(scene);
title(sprintf('Reconstructed Scene (%.5f deg/px)', degPerPixel));

mosaicInfo = struct();
mosaicInfo.dxStep = dxStep;
mosaicInfo.dyStep = dyStep;
mosaicInfo.camX = camX;
mosaicInfo.camY = camY;
mosaicInfo.camAngleDegX = camX * degPerPixel;
mosaicInfo.camAngleDegY = camY * degPerPixel;
mosaicInfo.degPerPixel = degPerPixel;
mosaicInfo.hitCount = hitCountCropped;
mosaicInfo.grayBg = grayBg;
mosaicInfo.vigMask = vigMask;
mosaicInfo.weightSum = weightSum;
end


function [scene, weightSum, hitCountRaw] = splatScene( ...
    framesDeVig, vigMask, grayBg, camX, camY, canvasH, canvasW, baseTop, baseLeft)

    [H, W, numChannels, numFrames] = size(framesDeVig);

    sceneSum    = zeros(canvasH, canvasW, numChannels, 'double');
    weightSum   = zeros(canvasH, canvasW, 1, 'double');
    hitCountRaw = zeros(canvasH, canvasW, 1, 'double');

    [gridX, gridY] = meshgrid(1:W, 1:H);
    pixWeightVec = reshape(max(vigMask .^ 2, 1e-3), [], 1); % [H*W, 1]

    for k = 1:numFrames
        tx = gridX + (baseLeft - 1) + camX(k);
        ty = gridY + (baseTop  - 1) + camY(k);

        x0 = floor(tx(:));
        y0 = floor(ty(:));
        fx = tx(:) - x0;
        fy = ty(:) - y0;

        % Each column is [H*W, 1] for one of the 4 bilinear neighbors
        cornersX = [x0,     x0 + 1, x0,     x0 + 1];
        cornersY = [y0,     y0,     y0 + 1, y0 + 1];
        cornersW = [ ...
            (1 - fx) .* (1 - fy), ...
            fx       .* (1 - fy), ...
            (1 - fx) .* fy,       ...
            fx       .* fy        ...
        ] .* pixWeightVec;

        for b = 1:4
            cx = cornersX(:, b);
            cy = cornersY(:, b);
            cw = cornersW(:, b);

            valid = (cx >= 1) & (cx <= canvasW) & (cy >= 1) & (cy <= canvasH) & (cw > 0);
            if ~any(valid), continue; end

            vx = cx(valid);
            vy = cy(valid);
            vw = cw(valid);
            linIdx = vy + (vx - 1) * canvasH;

            hitCountRaw = hitCountRaw + reshape( ...
                accumarray(linIdx, 1, [canvasH * canvasW, 1]), [canvasH, canvasW]);
            weightSum = weightSum + reshape( ...
                accumarray(linIdx, vw, [canvasH * canvasW, 1]), [canvasH, canvasW]);

            for c = 1:numChannels
                chImg = framesDeVig(:, :, c, k);
                chVec = chImg(:);
                vals = chVec(valid) .* vw;
                sceneSum(:, :, c) = sceneSum(:, :, c) + reshape( ...
                    accumarray(linIdx, vals, [canvasH * canvasW, 1]), [canvasH, canvasW]);
            end
        end
    end

    scene = zeros(canvasH, canvasW, numChannels, 'double');
    hasHits = weightSum > 1e-8;
    for c = 1:numChannels
        sc = ones(canvasH, canvasW, 'double') * grayBg(c);
        ss = sceneSum(:, :, c);
        sc(hasHits) = ss(hasHits) ./ weightSum(hasHits);
        scene(:, :, c) = sc;
    end
end


function grayBg = estimateSurroundGray(framesColor)
    [H, W, C, N] = size(framesColor);
    b = min(12, floor(min(H, W) / 8));
    mask = false(H, W);
    mask(1:b, :) = true;
    mask(end-b+1:end, :) = true;
    mask(:, 1:b) = true;
    mask(:, end-b+1:end) = true;

    grayBg = zeros(1, 1, C);
    sampleStep = max(1, floor(N / 30));
    for c = 1:C
        vals = [];
        for k = 1:sampleStep:N
            ch = framesColor(:, :, c, k);
            vals = [vals; ch(mask)]; %#ok<AGROW>
        end
        grayBg(1, 1, c) = median(vals);
    end
end


function [vigMask, radialGain] = estimateRadialVignette(framesColor, grayBg, strength)
    [H, W, C, N] = size(framesColor);
    sampleStep = max(1, floor(N / 40));
    energyMap = zeros(H, W);
    cnt = 0;
    for k = 1:sampleStep:N
        diffImg = 0;
        for c = 1:C
            diffImg = diffImg + (framesColor(:, :, c, k) - grayBg(c)).^2;
        end
        energyMap = energyMap + sqrt(diffImg / C);
        cnt = cnt + 1;
    end
    energyMap = energyMap / max(cnt, 1);

    [xx, yy] = meshgrid(1:W, 1:H);
    cx = (W + 1) / 2;
    cy = (H + 1) / 2;
    r = hypot(xx - cx, yy - cy);
    rMax = hypot(cx, cy);
    rNorm = min(r / rMax, 1);

    numBins = 25;
    binEdges = linspace(0, 1, numBins + 1);
    binCenters = 0.5 * (binEdges(1:end-1) + binEdges(2:end));
    binMed = zeros(1, numBins);
    for i = 1:numBins
        inBin = (rNorm >= binEdges(i)) & (rNorm < binEdges(i+1));
        if any(inBin)
            binMed(i) = median(energyMap(inBin));
        end
    end
    validBins = binMed > 0;
    if sum(validBins) >= 2
        binMed = interp1(binCenters(validBins), binMed(validBins), binCenters, 'pchip', 'extrap');
    end
    binMed = smoothdata(max(binMed, 1e-4), 'gaussian', 3);
    profile = interp1(binCenters, binMed, rNorm, 'linear', 'extrap');
    profile = profile / max(profile(:));

    vigMask = min(max(profile, 0.05), 1.0);
    rawGain = 1.0 ./ vigMask;
    cappedGain = min(rawGain, 3.0);
    radialGain = 1.0 + strength * (cappedGain - 1.0);
end


function [dy, dx] = estimateShiftXCorrPadded(img1, img2, maxStep)
    [H, W] = size(img1);
    fftH = 2^nextpow2(2 * H);
    fftW = 2^nextpow2(2 * W);

    F1 = fft2(img1, fftH, fftW);
    F2 = fft2(img2, fftH, fftW);
    cc = ifft2(F1 .* conj(F2), 'symmetric');

    cc = fftshift(cc);
    cy = floor(fftH / 2) + 1;
    cx = floor(fftW / 2) + 1;

    rMin = max(2, cy - maxStep);
    rMax = min(fftH - 1, cy + maxStep);
    cMin = max(2, cx - maxStep);
    cMax = min(fftW - 1, cx + maxStep);

    sub = cc(rMin:rMax, cMin:cMax);
    [~, idx] = max(sub(:));
    [py, px] = ind2sub(size(sub), idx);
    peakY = py + rMin - 1;
    peakX = px + cMin - 1;

    dySub = parabolicOffset(cc(peakY - 1, peakX), cc(peakY, peakX), cc(peakY + 1, peakX));
    dxSub = parabolicOffset(cc(peakY, peakX - 1), cc(peakY, peakX), cc(peakY, peakX + 1));

    dy = (peakY - cy) + dySub;
    dx = (peakX - cx) + dxSub;
end


function delta = parabolicOffset(vPrev, vCurr, vNext)
    denom = 2 * (vPrev - 2 * vCurr + vNext);
    if abs(denom) < 1e-12
        delta = 0;
    else
        delta = (vPrev - vNext) / denom;
        delta = max(min(delta, 0.5), -0.5);
    end
end