clear all; close all; clc;
%% =========================================================================
%  3D Vision for Multiple and Moving Cameras (2025/26) - Lab Evaluation
%  SECTION 2: Finding local matches between several views of an object
%
%  Uses: MATLAB Computer Vision Toolbox (detectSIFTFeatures, matchFeatures)
%        VGG-MVG toolbox (vgg_gui_F)
% =========================================================================

%% ===================== USER CONFIGURATION ================================

% Load intrinsic matrix from Section 1
load('./Section_1/section1_results.mat', 'A', 'imageWidth', 'imageHeight');
fprintf('Loaded intrinsic matrix A from Section 1.\n');
disp(A);

% Toolbox paths
scriptDir   = fileparts(mfilename('fullpath'));
vgg_path    = fullfile(scriptDir, 'vgg-mvg');
addpath(genpath(vgg_path));
fprintf('VGG-MVG toolbox loaded.\n\n');

% Scene configuration
sceneFolder = fullfile(scriptDir, 'SceneData');
sceneExt    = '.bmp';
numViews    = 8;
scaleFactor = 0.5;

%% =========================================================================
%  Scale intrinsic matrix
%% =========================================================================
if scaleFactor ~= 1
    A_scaled = A;
    A_scaled(1,1) = A(1,1) * scaleFactor;
    A_scaled(1,2) = A(1,2) * scaleFactor;
    A_scaled(1,3) = A(1,3) * scaleFactor;
    A_scaled(2,2) = A(2,2) * scaleFactor;
    A_scaled(2,3) = A(2,3) * scaleFactor;
    fprintf('Scaled intrinsic matrix (scale=%.2f):\n', scaleFactor);
    disp(A_scaled);
else
    A_scaled = A;
end

%% =========================================================================
%  PART 2.1: Load scene images
%% =========================================================================
fprintf('=============================================================\n');
fprintf(' PART 2.1: SCENE CAPTURE & DATASET\n');
fprintf('=============================================================\n\n');

images      = cell(1, numViews);
images_gray = cell(1, numViews);

for i = 1:numViews
    filename = fullfile(sceneFolder, sprintf('Scene_%d%s', i, sceneExt));
    imgraw = imread(filename);
    img = imrotate(imgraw, 90);
    if scaleFactor ~= 1
        img = imresize(img, scaleFactor);
    end
    images{i}      = img;
    images_gray{i} = rgb2gray(img);
    fprintf('Loaded view %d: %dx%d\n', i, size(img,2), size(img,1));
end

[imgH, imgW, ~] = size(images{1});
fprintf('\nWorking resolution: %dx%d\n\n', imgW, imgH);

% Mosaic of all views
figure('Name','Scene Mosaic');
montage(images, 'Size', [2 ceil(numViews/2)]);
title(sprintf('All %d captured views', numViews));

%% =========================================================================
%  PART 2.2: Detection, Description and Matching
%% =========================================================================
fprintf('=============================================================\n');
fprintf(' PART 2.2: DETECTION, DESCRIPTION AND MATCHING\n');
fprintf('=============================================================\n\n');

viewPairs = [
    1,3;
    3,4;
    1,4;
    3,5;
    5,7;
    2,3;
    1,5;
    3,7;
    1,2;
];
numPairs  = size(viewPairs, 1);

%% --- Helper function: pad images to same height for side-by-side ---
function I = hconcat_images(img1, img2)
    h1 = size(img1,1); h2 = size(img2,1); c = size(img1,3);
    h = max(h1,h2);
    if h1 < h, img1 = [img1; zeros(h-h1, size(img1,2), c, 'like', img1)]; end
    if h2 < h, img2 = [img2; zeros(h-h2, size(img2,2), c, 'like', img2)]; end
    I = [img1, img2];
end

%% --- Helper: compute F + Sampson epipolar error ---
function [F, nIn, ratio, meanErr, inlMask] = compute_F_sampson(loc1, loc2)
    F = []; nIn = 0; ratio = 0; meanErr = Inf;
    inlMask = false(size(loc1,1),1);
    if size(loc1,1) < 8, return; end
    try
        [F, inlMask] = estimateFundamentalMatrix(loc1, loc2, ...
            'Method','RANSAC','NumTrials',5000,'DistanceThreshold',0.9);
        nIn   = sum(inlMask);
        ratio = nIn / size(loc1,1) * 100;
        % Sampson distance (proper geometric error, in pixels)
        p1 = [loc1(inlMask,:), ones(nIn,1)]';   % 3×N
        p2 = [loc2(inlMask,:), ones(nIn,1)]';   % 3×N
        Fp1 = F * p1;      % epipolar lines in image 2
        Ftp2 = F' * p2;    % epipolar lines in image 1
        num = sum(p2 .* (F * p1), 1).^2;        % (x2'Fx1)^2
        den = Fp1(1,:).^2 + Fp1(2,:).^2 + Ftp2(1,:).^2 + Ftp2(2,:).^2;
        sampson = num ./ den;                    % Sampson distance^2
        meanErr = mean(sqrt(sampson));           % in PIXELS
    catch
    end
end

%% ---- SETUP 1: MATLAB SIFT (MaxRatio = 0.7) ----
fprintf('====== SETUP 1: SIFT + matchFeatures (MaxRatio=0.7) ======\n\n');

for p = 1:numPairs
    i1 = viewPairs(p,1); i2 = viewPairs(p,2);
    pts1 = detectSIFTFeatures(images_gray{i1});
    pts2 = detectSIFTFeatures(images_gray{i2});
    [f1, v1] = extractFeatures(images_gray{i1}, pts1, 'Method','SIFT');
    [f2, v2] = extractFeatures(images_gray{i2}, pts2, 'Method','SIFT');
    idx = matchFeatures(f1, f2, ...
    'Method','Exhaustive', ...
    'MaxRatio',0.7, ...
    'Unique',true);

    loc1 = v1(idx(:,1)).Location;
    loc2 = v2(idx(:,2)).Location;
    [F,nIn,ratio,meanErr,inlMask] = compute_F_sampson(loc1, loc2);

    results_s1(p).pair = [i1,i2]; results_s1(p).numMatches = size(idx,1);
    results_s1(p).numPts1 = pts1.Count; results_s1(p).numPts2 = pts2.Count;
    results_s1(p).loc1 = loc1; results_s1(p).loc2 = loc2;
    results_s1(p).F = F; results_s1(p).numInliersF = nIn;
    results_s1(p).inlierRatioF = ratio; results_s1(p).meanEpiErr = meanErr;
    results_s1(p).inliersF = inlMask;

    fprintf('  Pair (%d,%d): %d matches | %d F-inliers (%.1f%%) | Sampson=%.3f px\n', ...
        i1,i2, size(idx,1), nIn, ratio, meanErr);
end

%% ---- SETUP 2: MATLAB SIFT (MaxRatio = 1/1.5 ≈ 0.67, mimics vl_ubcmatch) ----
fprintf('\n====== SETUP 2: SIFT + matchFeatures (MaxRatio=1/1.5) ======\n\n');

for p = 1:numPairs
    i1 = viewPairs(p,1); i2 = viewPairs(p,2);
    pts1 = detectSIFTFeatures(images_gray{i1});
    pts2 = detectSIFTFeatures(images_gray{i2});
    [f1, v1] = extractFeatures(images_gray{i1}, pts1, 'Method','SIFT');
    [f2, v2] = extractFeatures(images_gray{i2}, pts2, 'Method','SIFT');
    idx = matchFeatures(f1, f2, 'Method','Exhaustive','MaxRatio',1/1.5,'Unique',true);

    loc1 = v1(idx(:,1)).Location;
    loc2 = v2(idx(:,2)).Location;
    [F,nIn,ratio,meanErr,inlMask] = compute_F_sampson(loc1, loc2);

    results_s2(p).pair = [i1,i2]; results_s2(p).numMatches = size(idx,1);
    results_s2(p).numPts1 = pts1.Count; results_s2(p).numPts2 = pts2.Count;
    results_s2(p).loc1 = loc1; results_s2(p).loc2 = loc2;
    results_s2(p).F = F; results_s2(p).numInliersF = nIn;
    results_s2(p).inlierRatioF = ratio; results_s2(p).meanEpiErr = meanErr;
    results_s2(p).inliersF = inlMask;

    fprintf('  Pair (%d,%d): %d matches | %d F-inliers (%.1f%%) | Sampson=%.3f px\n', ...
        i1,i2, size(idx,1), nIn, ratio, meanErr);
end

%% ---- SETUP 3: MATLAB SIFT (MaxRatio = 0.5, strict) ----
fprintf('\n====== SETUP 3: SIFT + matchFeatures (MaxRatio=0.5, strict) ======\n\n');

for p = 1:numPairs
    i1 = viewPairs(p,1); i2 = viewPairs(p,2);
    pts1 = detectSIFTFeatures(images_gray{i1});
    pts2 = detectSIFTFeatures(images_gray{i2});
    [f1, v1] = extractFeatures(images_gray{i1}, pts1, 'Method','SIFT');
    [f2, v2] = extractFeatures(images_gray{i2}, pts2, 'Method','SIFT');
    idx = matchFeatures(f1, f2, 'Method','Exhaustive','MatchThreshold',40,'MaxRatio',0.5);

    loc1 = v1(idx(:,1)).Location;
    loc2 = v2(idx(:,2)).Location;
    [F,nIn,ratio,meanErr,inlMask] = compute_F_sampson(loc1, loc2);

    % Also estimate homography
    H_est = []; nInH = 0;
    if size(idx,1) >= 4
        try
            mP1 = v1(idx(:,1)); mP2 = v2(idx(:,2));
            [tH, inH] = estimateGeometricTransform2D(mP1, mP2, ...
                'projective','MaxDistance',5,'Confidence',99,'MaxNumTrials',5000);
            H_est = tH.T'; nInH = sum(inH);
        catch; end
    end

    results_s3(p).pair = [i1,i2]; results_s3(p).numMatches = size(idx,1);
    results_s3(p).numPts1 = pts1.Count; results_s3(p).numPts2 = pts2.Count;
    results_s3(p).loc1 = loc1; results_s3(p).loc2 = loc2;
    results_s3(p).F = F; results_s3(p).numInliersF = nIn;
    results_s3(p).inlierRatioF = ratio; results_s3(p).meanEpiErr = meanErr;
    results_s3(p).inliersF = inlMask;
    results_s3(p).H = H_est; results_s3(p).numInliersH = nInH;

    fprintf('  Pair (%d,%d): %d matches | %d F-inliers (%.1f%%) | Sampson=%.3f px\n', ...
        i1,i2, size(idx,1), nIn, ratio, meanErr);
end

%% =========================================================================
%  Per-Octave Filtering Analysis (using detectSIFTFeatures Scale)
%% =========================================================================
fprintf('\n=============================================================\n');
fprintf(' PER-OCTAVE FILTERING ANALYSIS\n');
fprintf('=============================================================\n\n');

i1 = viewPairs(1,1); i2 = viewPairs(1,2);
pts1 = detectSIFTFeatures(images_gray{i1});
pts2 = detectSIFTFeatures(images_gray{i2});
[f1, v1] = extractFeatures(images_gray{i1}, pts1, 'Method','SIFT');
[f2, v2] = extractFeatures(images_gray{i2}, pts2, 'Method','SIFT');

oct1 = floor(log2(double(v1.Scale)));
oct2 = floor(log2(double(v2.Scale)));
uOcts = unique([oct1; oct2]);

fprintf('Pair (%d,%d): %d / %d keypoints\n', i1,i2, numel(oct1), numel(oct2));

idx_all = matchFeatures(f1, f2, 'Method','Exhaustive','MaxRatio',1/1.5,'Unique',true);
fprintf('ALL OCTAVES: %d matches\n\n', size(idx_all,1));

fprintf('%-8s %-8s %-8s %-10s\n','Octave','Pts1','Pts2','Matches');
fprintf('%s\n', repmat('-',1,36));

for oct = uOcts'
    m1 = (oct1==oct); m2 = (oct2==oct);
    if sum(m1)<2 || sum(m2)<2
        fprintf('%-8d %-8d %-8d too few\n', oct, sum(m1), sum(m2));
        continue;
    end
    io = matchFeatures(f1(m1,:), f2(m2,:), 'Method','Exhaustive','MaxRatio',1/1.5,'Unique',true);
    fprintf('%-8d %-8d %-8d %-10d\n', oct, sum(m1), sum(m2), size(io,1));
end

% Per-octave visualization
figure('Name','Keypoints per Octave');
imshow(images_gray{i1}); hold on;
clrs = lines(numel(uOcts));
for oi = 1:numel(uOcts)
    locs = v1(oct1==uOcts(oi)).Location;
    if ~isempty(locs), plot(locs(:,1), locs(:,2), '.', 'Color', clrs(oi,:), 'MarkerSize', 4); end
end
legend(arrayfun(@(o) sprintf('oct=%d',o), uOcts, 'UniformOutput',false), 'Location','bestoutside');
title(sprintf('SIFT keypoints per octave - View %d', i1));
hold off;

%% =========================================================================
%  Comparison Table
%% =========================================================================
fprintf('\n=============================================================\n');
fprintf(' NUMERICAL COMPARISON TABLE\n');
fprintf('=============================================================\n\n');

fprintf('%-6s %-22s %-22s %-22s\n','Pair','Setup1 (0.7)','Setup2 (1/1.5)','Setup3 (0.5)');
fprintf('%s\n', repmat('-',1,74));
for p = 1:numPairs
    pair_str = sprintf('(%d,%d)', viewPairs(p,1), viewPairs(p,2));
    s1 = sprintf('%d/%d/%.3f', results_s1(p).numMatches, results_s1(p).numInliersF, results_s1(p).meanEpiErr);
    s2 = sprintf('%d/%d/%.3f', results_s2(p).numMatches, results_s2(p).numInliersF, results_s2(p).meanEpiErr);
    s3 = sprintf('%d/%d/%.3f', results_s3(p).numMatches, results_s3(p).numInliersF, results_s3(p).meanEpiErr);
    fprintf('%-6s %-22s %-22s %-22s\n', pair_str, s1, s2, s3);
end

%% =========================================================================
%  PART 2.3: Selection of Best 4 Pairs + Best Configuration
%% =========================================================================
fprintf('\n=============================================================\n');
fprintf(' PART 2.3: BEST 4 CONFIGURATIONS\n');
fprintf('=============================================================\n\n');

% Collect all valid results
allResults = {};
setupNames = {'Setup1_Ratio07','Setup2_NNDR15','Setup3_Strict05'};
setupData  = {results_s1, results_s2, results_s3};
srcNames   = {'s1','s2','s3'};

for s = 1:3
    for p = 1:numPairs
        r = setupData{s}(p);
        if r.numInliersF > 0 && isfinite(r.meanEpiErr)
            allResults{end+1} = struct('setup',setupNames{s}, 'pairIdx',p, ...
                'pair',r.pair, 'inlierRatio',r.inlierRatioF, ...
                'epiErr',r.meanEpiErr, 'numInliers',r.numInliersF, ...
                'numMatches',r.numMatches, 'F',r.F, 'src',srcNames{s});
        end
    end
end

% Score: balance inlier ratio, error, and number of inliers
scores = zeros(1, numel(allResults));
for k = 1:numel(allResults)
    r = allResults{k};
    scores(k) = r.inlierRatio / (1 + r.epiErr) * log(1 + r.numInliers);
end
[~, sortIdx] = sort(scores, 'descend');
nBest = min(4, numel(sortIdx));
best4 = sortIdx(1:nBest);

fprintf('%-5s %-18s %-6s %-8s %-8s %-8s %-12s\n', ...
    'Rank','Setup','Pair','Matches','Inliers','Ratio%','Sampson(px)');
fprintf('%s\n', repmat('-',1,68));
for ri = 1:nBest
    r = allResults{best4(ri)};
    fprintf('%-5d %-18s (%d,%d)  %-8d %-8d %-8.1f %-12.4f\n', ...
        ri, r.setup, r.pair(1), r.pair(2), r.numMatches, r.numInliers, r.inlierRatio, r.epiErr);
end

%% =========================================================================
%  Visualize All 4 Best Pairs with correspondences
%% =========================================================================
fprintf('\n=============================================================\n');
fprintf(' VISUALIZING BEST 4 PAIRS\n');
fprintf('=============================================================\n\n');

for ri = 1:nBest
    r = allResults{best4(ri)};
    rv = setupData{find(strcmp(srcNames, r.src))}(r.pairIdx);
    loc1 = rv.loc1(rv.inliersF, :);
    loc2 = rv.loc2(rv.inliersF, :);

    I_combined = hconcat_images(images{r.pair(1)}, images{r.pair(2)});
    offset = size(images{r.pair(1)}, 2);
    nShow = min(50, size(loc1,1));
    clrs = lines(nShow);

    figure('Name', sprintf('Rank %d - %s (%d,%d)', ri, r.setup, r.pair(1), r.pair(2)));
    imshow(I_combined); hold on;
    for k = 1:nShow
        plot([loc1(k,1), loc2(k,1)+offset], [loc1(k,2), loc2(k,2)], ...
             '-', 'Color', clrs(k,:), 'LineWidth', 1);
        plot(loc1(k,1), loc1(k,2), 'go', 'MarkerSize', 4, 'LineWidth', 1.5);
        plot(loc2(k,1)+offset, loc2(k,2), 'go', 'MarkerSize', 4, 'LineWidth', 1.5);
    end
    title(sprintf('Rank %d: %s | (%d,%d) | %d inliers | Sampson=%.3f px', ...
        ri, r.setup, r.pair(1), r.pair(2), size(loc1,1), r.epiErr));
    hold off;
end

%% =========================================================================
%  Best Configuration: Detailed Results
%% =========================================================================
fprintf('\n=============================================================\n');
fprintf(' BEST CONFIGURATION: DETAILED RESULTS\n');
fprintf('=============================================================\n\n');

bestResult = allResults{best4(1)};
bestPair   = bestResult.pair;
bestSetup  = bestResult.setup;
bestF      = bestResult.F;

fprintf('Best: %s | Pair (%d,%d)\n\n', bestSetup, bestPair(1), bestPair(2));

% Get inlier points
rv = setupData{find(strcmp(srcNames, bestResult.src))}(bestResult.pairIdx);
inPts1 = rv.loc1(rv.inliersF, :);
inPts2 = rv.loc2(rv.inliersF, :);

% --- Homography ---
fprintf('ESTIMATED HOMOGRAPHY H:\n');
H_best = [];
try
    [tH,~] = estimateGeometricTransform2D(inPts1, inPts2, ...
        'projective','MaxDistance',5,'Confidence',99,'MaxNumTrials',5000);
    H_best = tH.T';
    disp(H_best);
catch ME
    fprintf('  Could not estimate H: %s\n', ME.message);
end

% --- Fundamental Matrix ---
fprintf('\nESTIMATED FUNDAMENTAL MATRIX F:\n');
disp(bestF);
fprintf('rank(F) = %d (should be 2)\n\n', rank(bestF));

% --- Panoramic image (proper blending for 3D scenes) ---
fprintf('Creating panoramic image...\n');
img1_rgb = images{bestPair(1)};
img2_rgb = images{bestPair(2)};

if ~isempty(H_best)
    figure('Name','Panoramic Image');
    try
        % Use MATLAB showMatchedFeatures + imwarp pipeline
        tform = projtform2d(H_best');

        % Compute output limits
        [xlim1, ylim1] = outputLimits(tform, [1 size(img1_rgb,2)], [1 size(img1_rgb,1)]);

        % Determine panorama canvas
        xMin = min(1, xlim1(1));
        xMax = max(size(img2_rgb,2), xlim1(2));
        yMin = min(1, ylim1(1));
        yMax = max(size(img2_rgb,1), ylim1(2));
        width  = round(xMax - xMin);
        height = round(yMax - yMin);

        xWorldLimits = [xMin, xMin + width];
        yWorldLimits = [yMin, yMin + height];
        panoramaView = imref2d([height, width], xWorldLimits, yWorldLimits);

        % Warp image 1 into panorama canvas
        warped1 = imwarp(img1_rgb, tform, 'OutputView', panoramaView);

        % Place image 2 on panorama canvas
        panorama = warped1;
        xOffset = round(1 - xMin) + 1;
        yOffset = round(1 - yMin) + 1;
        h2 = size(img2_rgb,1); w2 = size(img2_rgb,2);

        % Alpha blend where both images exist
        yRange = yOffset : min(yOffset+h2-1, height);
        xRange = xOffset : min(xOffset+w2-1, width);
        for c = 1:3
            slice = panorama(yRange, xRange, c);
            img2_slice = img2_rgb(1:numel(yRange), 1:numel(xRange), c);
            mask = (slice == 0);      % where warped1 is empty
            slice(mask) = img2_slice(mask);
            % Blend where both exist
            both = ~mask & (img2_slice > 0);
            slice(both) = uint8(0.5*double(slice(both)) + 0.5*double(img2_slice(both)));
            panorama(yRange, xRange, c) = slice;
        end

        imshow(panorama);
        title(sprintf('Panoramic Image - Pair (%d,%d)', bestPair(1), bestPair(2)));
        fprintf('Panorama created successfully.\n\n');
    catch ME
        fprintf('  Panorama failed: %s\n', ME.message);
        fprintf('  (Expected for 3D scenes — H is only valid for planar scenes or pure rotation)\n\n');
        imshow(hconcat_images(img1_rgb, img2_rgb));
        title('Side-by-side (panorama not applicable for 3D scene)');
    end
else
    fprintf('  No valid homography — skipping panorama.\n\n');
end

% --- Epipolar Lines Visualization ---
fprintf('Drawing epipolar lines...\n');
figure('Name','Epipolar Lines');

subplot(1,2,1); imshow(img1_rgb); hold on;
title(sprintf('Image %d - Selected Points', bestPair(1)));

subplot(1,2,2); imshow(img2_rgb); hold on;
title(sprintf('Image %d - Epipolar Lines', bestPair(2)));

nLines = min(15, size(inPts1,1));
clrs = lines(nLines);
w2 = size(img2_rgb,2); h2 = size(img2_rgb,1);

for k = 1:nLines
    x1h = [inPts1(k,:), 1]';
    l2  = bestF * x1h;   % epipolar line: l = F*x1
    a = l2(1); b = l2(2); c = l2(3);

    % Line-border intersections
    pts = [];
    y_at_x0 = -c/b;        if y_at_x0>=0 && y_at_x0<=h2, pts=[pts; 0, y_at_x0]; end
    y_at_xw = -(c+a*w2)/b; if y_at_xw>=0 && y_at_xw<=h2, pts=[pts; w2, y_at_xw]; end
    x_at_y0 = -c/a;        if x_at_y0>=0 && x_at_y0<=w2, pts=[pts; x_at_y0, 0]; end
    x_at_yh = -(c+b*h2)/a; if x_at_yh>=0 && x_at_yh<=w2, pts=[pts; x_at_yh, h2]; end

    % Plot point in image 1
    subplot(1,2,1);
    plot(inPts1(k,1), inPts1(k,2), 'o', 'Color', clrs(k,:), 'MarkerSize', 8, 'LineWidth', 2);

    % Plot epipolar line + matched point in image 2
    subplot(1,2,2);
    if size(pts,1) >= 2
        plot(pts(1:2,1), pts(1:2,2), '-', 'Color', clrs(k,:), 'LineWidth', 1.5);
    end
    plot(inPts2(k,1), inPts2(k,2), 'o', 'Color', clrs(k,:), 'MarkerSize', 8, 'LineWidth', 2);
end

subplot(1,2,1); hold off;
subplot(1,2,2); hold off;
sgtitle(sprintf('Epipolar Geometry - Pair (%d,%d) | F rank=%d', ...
    bestPair(1), bestPair(2), rank(bestF)));

% --- VGG GUI attempt ---
fprintf('\nAttempting VGG GUI (vgg_gui_F)...\n');
try
    vgg_gui_F(images_gray{bestPair(1)}, images_gray{bestPair(2)}, bestF');
    fprintf('VGG GUI launched. Move mouse to see epipolar lines. Take screenshots!\n');
catch ME
    fprintf('  VGG GUI unavailable: %s\n', ME.message);
    fprintf('  Using manual epipolar line visualization above instead.\n');
end

%% =========================================================================
%  Save for Section 3
%% =========================================================================
fprintf('\n=============================================================\n');
fprintf(' SAVING RESULTS\n');
fprintf('=============================================================\n\n');

save('section2_results.mat', ...
    'A_scaled', 'images', 'images_gray', 'numViews', 'scaleFactor', ...
    'imgW', 'imgH', 'viewPairs', ...
    'results_s1', 'results_s2', 'results_s3', ...
    'allResults', 'best4', 'bestF', 'bestPair', 'bestSetup');

fprintf('Saved to section2_results.mat\n');
fprintf('=============================================================\n');
fprintf(' SECTION 2 COMPLETE\n');
fprintf('=============================================================\n');