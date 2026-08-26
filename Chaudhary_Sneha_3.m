clear all; close all; clc;
%% =========================================================================
%  3D Vision for Multiple and Moving Cameras (2025/26) - Lab Evaluation
%  SECTION 3: 3D Reconstruction and Calibration
%
%  Pipeline:
%    3.1  N-view consistent matching
%    3.2  Initial projective reconstruction (2 cameras)
%    3.3  Projective Bundle Adjustment (N cameras)
%    3.4  Refined Fundamental Matrix from optimized P's
%    3.5  Euclidean reconstruction via Essential Matrix
%    3.6  Multi-camera Euclidean resectioning + visualization
%
%  Requires: ACT_lite toolbox, extra_funs, vgg-mvg toolbox
% =========================================================================

%% ===================== USER CONFIGURATION ================================
rng(43.5);
% Root of the Lab_Evaluation folder (one level above Section_3/)
scriptDir = fileparts(fileparts(mfilename('fullpath')));

% Toolbox paths
ACT_path   = fullfile(scriptDir, 'LAVI (2)', 'ACT_lite');
extra_path = fullfile(scriptDir, 'LAVI (2)', 'extra_funs');
vgg_path   = fullfile(scriptDir, 'vgg-mvg');

addpath(genpath(ACT_path));
addpath(genpath(extra_path));
if exist(vgg_path, 'dir'), addpath(genpath(vgg_path)); end
warning off;

% Load Section 1 results (intrinsic matrix)
load(fullfile(scriptDir, 'Section_1', 'section1_results.mat'), 'A');
fprintf('Loaded intrinsic matrix A from Section 1:\n'); disp(A);

% Load Section 2 results (images, matches, best config)
load(fullfile(scriptDir, 'section2_results.mat'));
fprintf('Loaded Section 2 results: %d views, scaleFactor=%.2f\n\n', numViews, scaleFactor);

% Use scaled intrinsic matrix
K = A_scaled;
fprintf('Using scaled K (scale=%.2f):\n', scaleFactor); disp(K);

% Scene images folder
sceneFolder = fullfile(scriptDir, 'Section_2', 'SceneData');
sceneExt    = '.bmp';

%% =========================================================================
%  STEP 3.1: N-View Consistent Matching
%% =========================================================================
fprintf('=============================================================\n');
fprintf(' STEP 3.1: N-VIEW CONSISTENT MATCHING\n');
fprintf('=============================================================\n\n');

% Select which views to use (use the best adjacent views from Section 2)
% Based on Section 2 results: views 1-4 had the most matches
selectedViews = [1, 2, 4, 6 8];  % Adjust based on your Section 2 results
ncam = numel(selectedViews);
fprintf('Using %d views: %s\n\n', ncam, mat2str(selectedViews));

% Detect SIFT and extract descriptors for selected views
fprintf('Detecting SIFT features...\n');
allPts   = cell(1, ncam);
allDesc  = cell(1, ncam);

for v = 1:ncam
    idx = selectedViews(v);
    img_gray = images_gray{idx};
    if isa(img_gray, 'single')
        img_gray = uint8(img_gray);
    end
    pts = detectSIFTFeatures(img_gray);
    [desc, validPts] = extractFeatures(img_gray, pts, 'Method', 'SIFT');
    allPts{v}  = validPts;
    allDesc{v} = desc;
    fprintf('  View %d (image %d): %d keypoints\n', v, idx, validPts.Count);
end

%% =========================================================
% Pairwise matching between ALL view pairs
%% =========================================================
fprintf('\nPairwise matching (ALL view pairs)...\n');

pairMatches = cell(ncam, ncam);
pairScores  = zeros(ncam, ncam);

bestScore = -inf;
bestPair  = [1 2];

for i = 1:ncam-1

    for j = i+1:ncam

        % -------------------------------------------------
        % Feature matching
        % -------------------------------------------------
        idx = matchFeatures(allDesc{i}, allDesc{j}, ...
            'Method', 'Exhaustive', ...
            'MatchThreshold', 50, ...
            'MaxRatio', 0.7, ...
            'Unique', true);

        if size(idx,1) < 8
            fprintf('  Pair (%d,%d): insufficient matches\n', i, j);
            continue;
        end

        matched1 = allPts{i}(idx(:,1)).Location;
        matched2 = allPts{j}(idx(:,2)).Location;

        % -------------------------------------------------
        % Fundamental matrix estimation
        % -------------------------------------------------
        [~, inliers] = estimateFundamentalMatrix( ...
            matched1, matched2, ...
            'Method', 'RANSAC', ...
            'NumTrials', 5000, ...
            'DistanceThreshold', 1.0);

        idx = idx(inliers,:);

        ninliers = size(idx,1);

        if ninliers < 20
            fprintf('  Pair (%d,%d): too few inliers\n', i, j);
            continue;
        end

        % -------------------------------------------------
        % Pair scoring
        % -------------------------------------------------
        baseline = abs(j - i);

        % Favor:
        %   - many inliers
        %   - larger baseline
        score = ninliers * baseline;

        pairMatches{i,j} = idx;
        pairScores(i,j)  = score;

        fprintf('  Pair (%d,%d): %d inliers | baseline=%d | score=%.1f\n', ...
            i, j, ninliers, baseline, score);

        if score > bestScore
            bestScore = score;
            bestPair = [i j];
        end

    end
end

fprintf('\nBEST INITIAL PAIR: (%d,%d)\n', ...
    bestPair(1), bestPair(2));

%% =========================================================
% Build initial tracks from BEST pair
%% =========================================================
fprintf('\nBuilding initial tracks from best pair...\n');

cam1 = bestPair(1);
cam2 = bestPair(2);

m12 = pairMatches{cam1, cam2};

tracks = nan(size(m12,1), ncam);

tracks(:, cam1) = m12(:,1);
tracks(:, cam2) = m12(:,2);

fprintf('Initial tracks from pair (%d,%d): %d\n', ...
    cam1, cam2, size(tracks,1));

% --- Track statistics ---
nVisible = sum(~isnan(tracks), 2);
fprintf('Total tracks: %d\n', size(tracks,1));
fprintf('Tracks visible in 2 views: %d\n', sum(nVisible == 2));

% ---------------------------------------------------------
% Add matches from neighboring cameras via reference-camera propagation
% ---------------------------------------------------------
fprintf('\nPropagating tracks to remaining cameras...\n');

for newCam = 1:ncam
    
    if newCam == cam1 || newCam == cam2
        continue;
    end
    
    % Try matching with cam1 (the reference camera)
    refCam = cam1;
    
    % Get the pairwise matches between refCam and newCam
    if refCam < newCam
        mNew = pairMatches{refCam, newCam};
    else
        mNew = pairMatches{newCam, refCam};
    end
    
    if isempty(mNew)
        fprintf('  No matches between camera %d and %d\n', refCam, newCam);
        continue;
    end
    
    fprintf('  Camera %d: propagating via camera %d (%d matches available)\n', ...
        newCam, refCam, size(mNew,1));
    
    % For each existing track in refCam, check if it has a match in newCam
    nPropagated = 0;
    for t = 1:size(tracks,1)
        
        if isnan(tracks(t, refCam))
            continue;
        end
        
        refIdx = tracks(t, refCam);
        
        % Find this refIdx in the match table
        if refCam < newCam
            matchRow = find(mNew(:,1) == refIdx, 1);
            if ~isempty(matchRow)
                tracks(t, newCam) = mNew(matchRow, 2);
                nPropagated = nPropagated + 1;
            end
        else
            matchRow = find(mNew(:,2) == refIdx, 1);
            if ~isempty(matchRow)
                tracks(t, newCam) = mNew(matchRow, 1);
                nPropagated = nPropagated + 1;
            end
        end
    end
    
    fprintf('    Propagated %d tracks to camera %d\n', nPropagated, newCam);
end

% For now: use all tracks (all have 2 views from the best pair)
validTracks = tracks(nVisible >= 2, :);
npoints = size(validTracks, 1);
fprintf('\nUsing %d tracks for reconstruction.\n\n', npoints);

% Build observation matrix q(3, npoints, ncam) and visibility matrix vp(npoints, ncam)
q_obs = zeros(3, npoints, ncam);
vp    = zeros(npoints, ncam);

for v = 1:ncam
    for pt = 1:npoints
        if ~isnan(validTracks(pt, v))
            loc = allPts{v}(validTracks(pt, v)).Location;
            q_obs(:, pt, v) = [loc(1); loc(2); 1];
            vp(pt, v) = 1;
        end
    end
end

fprintf('Observation matrix: %d points x %d cameras\n', npoints, ncam);
fprintf('Visibility: %.1f%% of entries observed\n\n', 100*sum(vp(:))/(npoints*ncam));

% Visualize detected points in each view (for report)
fprintf('Visualizing detected points in each view...\n');
for v = 1:ncam
    idx = selectedViews(v);
    figure('Name', sprintf('View %d - Detected Points', idx));
    imshow(images{idx}); hold on;
    visiblePts = find(vp(:,v));
    locs = q_obs(1:2, visiblePts, v);
    plot(locs(1,:), locs(2,:), 'g+', 'MarkerSize', 6, 'LineWidth', 1);
    title(sprintf('View %d (image %d): %d matched points', v, idx, numel(visiblePts)));
    hold off;
end

%% =========================================================================
%  STEP 3.2: Initial Projective Reconstruction (2 cameras)
%% =========================================================================
fprintf('\n=============================================================\n');
fprintf(' STEP 3.2: INITIAL PROJECTIVE RECONSTRUCTION (2 cameras)\n');
fprintf('=============================================================\n\n');

% cam1 and cam2 already set from bestPair above

% Get points visible in both cameras
visBoth = (vp(:,cam1) == 1) & (vp(:,cam2) == 1);
q_pair  = q_obs(:, visBoth, [cam1, cam2]);  % (3, npoints_pair, 2)
npts_pair = sum(visBoth);
fprintf('Points visible in views %d and %d: %d\n', cam1, cam2, npts_pair);

% Compute Fundamental Matrix using FDLT_Norm (from your Lab 6)
fprintf('\nComputing Fundamental Matrix (FDLT_Norm)...\n');
[F_init, cost_F] = FDLT_Norm(q_pair(:,:,1), q_pair(:,:,2));
fprintf('F computed. Minimum singular value = %.6f\n', cost_F);
fprintf('rank(F) = %d (should be 2)\n\n', rank(F_init));

% Compute projection matrices from F (Hartley canonical form)
% P1 = [I | 0], P2 = [[e']x * F + e' * v' | lambda * e']
% Simplified: P1 = [I|0], P2 = [skew(e')*F | e']
[e2, ~] = NumKernel(F_init');  % Left kernel of F = right kernel of F'
e2x = Cross2Matrix(e2);

P_proj = zeros(3, 4, 2);
P_proj(:,:,1) = [eye(3), zeros(3,1)];
P_proj(:,:,2) = [e2x * F_init, e2];

fprintf('Initial projection matrices (projective):\n');
fprintf('P1 = [I | 0]\n');
fprintf('P2 =\n'); disp(P_proj(:,:,2));

% Linear triangulation
fprintf('Triangulating %d points...\n', npts_pair);
X3d_proj = linear_triangulation(q_pair, P_proj);
valid = abs(X3d_proj(4,:)) > 1e-10;
X3d_proj(:,valid) = X3d_proj(:,valid) ./ X3d_proj(4,valid);

% Compute reprojected points
q_reproj = project_points(P_proj(:,:,1:2), X3d_proj);

% Reprojection error (initial, 2-camera)
fprintf('\n--- Initial 2-camera reprojection error ---\n');
draw_reproj_error(q_pair, P_proj(:,:,1:2), X3d_proj);
title('Reprojection Error - Initial 2-Camera Projective');

err_init = ErrorRetroproy(q_pair, P_proj(:,:,1:2), X3d_proj) / 2;
fprintf('Mean reprojection error (2-cam, initial): %.4f pixels\n\n', err_init);

%% =========================================================================
%  STEP 3.3: Projective Bundle Adjustment (N cameras)
%% =========================================================================
fprintf('=============================================================\n');
fprintf(' STEP 3.3: PROJECTIVE BUNDLE ADJUSTMENT (%d cameras)\n', ncam);
fprintf('=============================================================\n\n');

% --- 3.3a: Resectioning — add cameras 3, 4, ... one by one ---
fprintf('--- Resectioning: Adding cameras one by one ---\n\n');

P_all = zeros(3, 4, ncam);
P_all(:,:,cam1) = P_proj(:,:,1);
P_all(:,:,cam2) = P_proj(:,:,2);

% For resectioning, we need the full X3d for all points (not just pair)
% Initialize X3d for all npoints; use NaN for points not yet triangulated
X3d_all = nan(4, npoints);

% Fill in triangulated points from the initial pair
idxBoth = find(visBoth);
for k = 1:npts_pair
    X3d_all(:, idxBoth(k)) = X3d_proj(:, k);
end

% Determine camera order for resectioning (skip the initial pair)
camsToAdd = setdiff(1:ncam, [cam1, cam2]);
for ci = 1:numel(camsToAdd)
    cam = camsToAdd(ci);
    fprintf('Adding camera %d...\n', cam);
    
    % Find points visible in this camera AND already triangulated
    visThisCam = find(vp(:, cam) == 1);
    hasX3d     = find(~isnan(X3d_all(1,:)));
    common     = intersect(visThisCam, hasX3d);
    
    if numel(common) < 6
        fprintf('  WARNING: Only %d common points. Skipping camera %d.\n', numel(common), cam);
        continue;
    end
    fprintf('  Using %d common points for resectioning.\n', numel(common));
    
    % DLT resectioning: solve for P using 3D-2D correspondences
    % Set up linear system: for each point, 2 equations
    A_resect = zeros(2*numel(common), 12);
    for k = 1:numel(common)
        pt_idx = common(k);
        X = X3d_all(:, pt_idx)';   % 1x4
        x = q_obs(1, pt_idx, cam);
        y = q_obs(2, pt_idx, cam);
        w = q_obs(3, pt_idx, cam);
        
        A_resect(2*k-1, :) = [zeros(1,4), -w*X, y*X];
        A_resect(2*k,   :) = [w*X, zeros(1,4), -x*X];
    end
    
    [~, ~, V_r] = svd(A_resect, 0);
    p_vec = V_r(:, end);
    P_all(:,:,cam) = reshape(p_vec, 4, 3)';
    
    % Triangulate new points visible in this camera + any earlier camera
    for prevCam = 1:cam-1
        visBothNew = (vp(:, prevCam) == 1) & (vp(:, cam) == 1) & isnan(X3d_all(1,:))';
        newPts = find(visBothNew);
        if ~isempty(newPts)
            q_new = zeros(3, numel(newPts), 2);
            q_new(:,:,1) = q_obs(:, newPts, prevCam);
            q_new(:,:,2) = q_obs(:, newPts, cam);
            P_pair = cat(3, P_all(:,:,prevCam), P_all(:,:,cam));
            X_new = linear_triangulation(q_new, P_pair);
            valid = abs(X_new(4,:)) > 1e-10;
            X_new(:,valid) = X_new(:,valid) ./ X_new(4,valid);
            for kk = 1:numel(newPts)
                X3d_all(:, newPts(kk)) = X_new(:, kk);
            end
            fprintf('  Triangulated %d new points from cameras %d+%d.\n', numel(newPts), prevCam, cam);
        end
    end
end

% Remove points that were never triangulated
validX3d = ~isnan(X3d_all(1,:));
X3d_resect = X3d_all(:, validX3d);
q_resect   = q_obs(:, validX3d, :);
vp_resect  = vp(validX3d, :);
npts_resect = sum(validX3d);

fprintf('\nAfter resectioning: %d cameras, %d 3D points\n', ncam, npts_resect);

% Reprojection error after resectioning
fprintf('\n--- Reprojection error AFTER RESECTIONING ---\n');
draw_reproj_error(q_resect, P_all, X3d_resect, vp_resect);
title('Reprojection Error - After Resectioning');

err_resect = ErrorRetroproy(q_resect, P_all, X3d_resect) / ncam;
fprintf('Mean reprojection error (after resectioning): %.4f pixels\n\n', err_resect);

% --- 3.3b: Projective Bundle Adjustment ---
fprintf('--- Running Projective Bundle Adjustment ---\n');
fprintf('  (Optimizing %d cameras and %d points jointly...)\n\n', ncam, npts_resect);

[P_ba, X3d_ba, q_ba] = BAProjectiveCalib(q_resect, P_all, X3d_resect, vp_resect);

fprintf('--- Reprojection error AFTER BUNDLE ADJUSTMENT ---\n');
draw_reproj_error(q_resect, P_ba, X3d_ba, vp_resect);
title('Reprojection Error - After Bundle Adjustment');

err_ba = ErrorRetroproy(q_resect, P_ba, X3d_ba) / ncam;
fprintf('Mean reprojection error (after BA): %.4f pixels\n', err_ba);
fprintf('Improvement: %.1f%% reduction from resectioning\n\n', (1-err_ba/err_resect)*100);

%% =========================================================================
%  STEP 3.4: Refined Fundamental Matrix from optimized P's
%% =========================================================================
fprintf('=============================================================\n');
fprintf(' STEP 3.4: REFINED FUNDAMENTAL MATRIX\n');
fprintf('=============================================================\n\n');

% Compute F from the optimized projection matrices (cameras 1 and 2)
try
    F_refined = vgg_F_from_P(P_ba(:,:,1), P_ba(:,:,2));
    fprintf('Refined F (from vgg_F_from_P):\n');
    disp(F_refined);
    fprintf('rank(F_refined) = %d (should be 2)\n\n', rank(F_refined));
catch
    % Manual computation if vgg_F_from_P not available
    fprintf('vgg_F_from_P not available. Computing manually...\n');
    % e2 = P2 * C1, where C1 = null(P1) is the 4x1 camera centre
    C1_ref = NumKernel(P_ba(:,:,1));        % 4x1 null vector of P1
    e2_ref = P_ba(:,:,2) * C1_ref;         % 3x1 epipole in image 2
    e2x_ref = Cross2Matrix(e2_ref);
    % F = [e2]x * P2 * pinv(P1)
    F_refined = e2x_ref * P_ba(:,:,2) * pinv(P_ba(:,:,1));
    F_refined = F_refined / norm(F_refined, 'fro');
    fprintf('Refined F (manual):\n');
    disp(F_refined);
    fprintf('rank(F_refined) = %d\n\n', rank(F_refined));
end

fprintf('Compare with initial F:\n');
fprintf('Initial F:\n'); disp(F_init);

%% =========================================================================
%  STEP 3.5: Euclidean Reconstruction via Essential Matrix
%% =========================================================================
fprintf('=============================================================\n');
fprintf(' STEP 3.5: EUCLIDEAN RECONSTRUCTION\n');
fprintf('=============================================================\n\n');

% Essential Matrix: E = K' * F * K
E = K' * F_refined * K;

% Enforce rank-2 constraint and equal singular values
[Ue, Se, Ve] = svd(E);
sigma = (Se(1,1) + Se(2,2)) / 2;
E = Ue * diag([sigma, sigma, 0]) * Ve';
fprintf('Essential Matrix E:\n'); disp(E);

% Decompose E into R, t (4 possible solutions)
W = [0 -1 0; 1 0 0; 0 0 1];

R_candidates = zeros(3,3,4);
t_candidates = zeros(3,4);

R_candidates(:,:,1) =  Ue * W  * Ve';
R_candidates(:,:,2) =  Ue * W  * Ve';
R_candidates(:,:,3) =  Ue * W' * Ve';
R_candidates(:,:,4) =  Ue * W' * Ve';

t_candidates(:,1) =  Ue(:,3);
t_candidates(:,2) = -Ue(:,3);
t_candidates(:,3) =  Ue(:,3);
t_candidates(:,4) = -Ue(:,3);

% Ensure proper rotation (det(R) = +1)
for k = 1:4
    if det(R_candidates(:,:,k)) < 0
        R_candidates(:,:,k) = -R_candidates(:,:,k);
    end
end

% Test all 4 solutions: triangulate and check cheirality (points in front)
fprintf('Testing 4 (R,t) candidates...\n');

% Use points visible in both cameras 1 and 2 (after BA)
visBoth_ba = (vp_resect(:,1) == 1) & (vp_resect(:,2) == 1);
q_euc_pair = q_resect(:, visBoth_ba, [1,2]);
npts_euc   = sum(visBoth_ba);

best_config = 0;
best_nfront = 0;

K_both = zeros(3,3,2);
K_both(:,:,1) = K;
K_both(:,:,2) = K;

for k = 1:4
    R_k = R_candidates(:,:,k);
    t_k = t_candidates(:,k);
    
    % Triangulate using TriangEuc
    Q_k = TriangEuc(R_k, t_k, K_both, q_euc_pair);
    
    % Check cheirality: points should be in front of both cameras
    % Camera 1 (at origin): Z > 0
    % Camera 2: P2=K[R|t], so point in cam2 frame is R*Q + t
    Q_aff = Q_k(1:3,:);
    inFront1 = Q_aff(3,:) > 0;
    Q_cam2 = R_k * Q_aff + t_k;
    inFront2 = Q_cam2(3,:) > 0;
    
    nFront = sum(inFront1 & inFront2);
    fprintf('  Config %d: %d/%d points in front of both cameras\n', k, nFront, npts_euc);
    
    if nFront > best_nfront
        best_nfront = nFront;
        best_config = k;
    end
end

R_euc = R_candidates(:,:,best_config);
t_euc = t_candidates(:,best_config);
fprintf('\nBest configuration: %d (%d/%d points in front)\n', best_config, best_nfront, npts_euc);
fprintf('R =\n'); disp(R_euc);
fprintf('t = [%.6f; %.6f; %.6f]\n\n', t_euc(1), t_euc(2), t_euc(3));

% Final Euclidean triangulation with best (R,t)
Q_euc = TriangEuc(R_euc, t_euc, K_both, q_euc_pair);
fprintf('Triangulated %d Euclidean 3D points.\n\n', size(Q_euc,2));

%% =========================================================================
%  STEP 3.6: Multi-Camera Euclidean Resectioning + Visualization
%% =========================================================================
fprintf('=============================================================\n');
fprintf(' STEP 3.6: MULTI-CAMERA EUCLIDEAN RESECTIONING\n');
fprintf('=============================================================\n\n');

% Euclidean projection matrices for cameras 1 and 2
P_euc = zeros(3, 4, ncam);
P_euc(:,:,1) = K * [eye(3), zeros(3,1)];
P_euc(:,:,2) = K * [R_euc, t_euc];

% Map the full X3d to Euclidean coordinates
% For now, use Q_euc for the points visible in cameras 1&2
% Then resection cameras 3, 4, ...

% Build full Euclidean X3d array
X3d_euc_all = nan(4, npts_resect);
idxEuc = find(visBoth_ba);
for k = 1:numel(idxEuc)
    X3d_euc_all(:, idxEuc(k)) = Q_euc(:, k);
end

% Resection remaining cameras
for cam = 3:ncam
    visThisCam = find(vp_resect(:, cam) == 1);
    hasX3d = find(~isnan(X3d_euc_all(1,:)));
    common = intersect(visThisCam, hasX3d);
    
    if numel(common) < 6
        fprintf('Camera %d: only %d points — skipping.\n', cam, numel(common));
        continue;
    end
    
    % DLT resectioning in Euclidean space
    A_resect = zeros(2*numel(common), 12);
    for k = 1:numel(common)
        pt_idx = common(k);
        X = X3d_euc_all(:, pt_idx)';
        x = q_resect(1, pt_idx, cam);
        y = q_resect(2, pt_idx, cam);
        w = q_resect(3, pt_idx, cam);
        A_resect(2*k-1, :) = [zeros(1,4), -w*X, y*X];
        A_resect(2*k,   :) = [w*X, zeros(1,4), -x*X];
    end
    worldPoints = X3d_euc_all(1:3, common)';
    imagePoints = q_resect(1:2, common, cam)';

    camParams = cameraParameters('IntrinsicMatrix', K');

    [orientation, location] = estimateWorldCameraPose( ...
        imagePoints, ...
        worldPoints, ...
        camParams);

    R_cam = orientation';
    t_cam = -R_cam * location';

    P_euc(:,:,cam) = K * [R_cam, t_cam];
    fprintf('Camera %d resectioned using %d points.\n', cam, numel(common));
    
    % Triangulate new points
    for prevCam = 1:cam-1
        visBothNew = (vp_resect(:,prevCam)==1) & (vp_resect(:,cam)==1) & isnan(X3d_euc_all(1,:))';
        newPts = find(visBothNew);
        if ~isempty(newPts)
            q_new = zeros(3, numel(newPts), 2);
            q_new(:,:,1) = q_resect(:, newPts, prevCam);
            q_new(:,:,2) = q_resect(:, newPts, cam);
            P_pair = cat(3, P_euc(:,:,prevCam), P_euc(:,:,cam));
            X_new = linear_triangulation(q_new, P_pair);
            for kk = 1:numel(newPts)
                X3d_euc_all(:, newPts(kk)) = X_new(:, kk);
            end
        end
    end
end

% Final valid points
validEuc = ~isnan(X3d_euc_all(1,:));
X3d_euc_final = X3d_euc_all(:, validEuc);
q_euc_final   = q_resect(:, validEuc, :);
vp_euc_final  = vp_resect(validEuc, :);
npts_final = sum(validEuc);

fprintf('\nFinal Euclidean reconstruction: %d 3D points, %d cameras\n\n', npts_final, ncam);

% --- 3.6a: Reprojection error (all cameras) ---
fprintf('--- Final Euclidean Reprojection Error ---\n');
draw_reproj_error(q_euc_final, P_euc, X3d_euc_final, vp_euc_final);
title('Reprojection Error - Final Euclidean Reconstruction');

err_euc = ErrorRetroproy(q_euc_final, P_euc, X3d_euc_final) / ncam;
fprintf('Mean reprojection error (Euclidean): %.4f pixels\n\n', err_euc);

% --- 3.6b: 3D Point Cloud Visualization ---
fprintf('--- 3D Point Cloud Visualizations ---\n\n');

Q_aff = un_homogenize_coords(X3d_euc_final);

% Remove outliers (points too far from median)
medQ = median(Q_aff, 2);
dists = sqrt(sum((Q_aff - medQ).^2, 1));
inlierMask = dists < 3 * median(dists);
Q_clean = Q_aff(:, inlierMask);
fprintf('Removed %d outliers (%.1f%%). %d clean points remain.\n', ...
    sum(~inlierMask), 100*sum(~inlierMask)/size(Q_aff,2), size(Q_clean,2));

% --- Figure 1: Point cloud alone ---
figure('Name', '3D Point Cloud - Scene Only');
scatter3(Q_clean(1,:), Q_clean(2,:), Q_clean(3,:), 5, 'b', 'filled');
axis equal; grid on;
xlabel('X'); ylabel('Y'); zlabel('Z');
title(sprintf('3D Point Cloud (%d points)', size(Q_clean,2)));
view(45, 30);

% --- Figure 2: Point cloud + pyramid cameras via draw_scene ---
% Extract K, R_cam, and camera centres T from each P_euc = K[R|t]
K_all = zeros(3,3,ncam);
R_all = zeros(3,3,ncam);
T_all = zeros(3,ncam);
for cam = 1:ncam
    K_all(:,:,cam) = K;
    Rcam           = K \ P_euc(1:3,1:3,cam);   % rotation
    tcam           = K \ P_euc(:,4,cam);        % translation vector
    R_all(:,:,cam) = Rcam;
    T_all(:,cam)   = -Rcam' * tcam;             % camera centre in world
end

Q_draw = homogenize_coords(Q_clean);  % 4×npts homogeneous

figure('Name', '3D Point Cloud with Cameras');
global r; r = [];   % let draw_scene auto-size the frustum pyramids
draw_scene(Q_draw, K_all, R_all, T_all);
title(sprintf('3D Reconstruction: %d points + %d cameras', size(Q_clean,2), ncam));
view(45, 30);

% Multiple viewpoints for report
figure('Name', '3D Point Cloud - Multiple Views');
views = [0 0; 0 90; 45 30; -45 30];
viewNames = {'Front', 'Top', 'Perspective 1', 'Perspective 2'};
for v = 1:4
    subplot(2,2,v);
    scatter3(Q_clean(1,:), Q_clean(2,:), Q_clean(3,:), 3, 'b', 'filled');
    axis equal; grid on;
    xlabel('X'); ylabel('Y'); zlabel('Z');
    title(viewNames{v});
    view(views(v,1), views(v,2));
end
sgtitle('3D Point Cloud - Multiple Viewpoints');

% --- 3.6c: EXTRA — RGB colored point cloud ---
fprintf('\n--- EXTRA: RGB Colored Point Cloud ---\n');

% For each 3D point, extract color from the best-viewing camera
colors_rgb = zeros(3, size(Q_clean,2));
% inlierMask is a logical over npts_final; local indices index into vp_euc_final/q_euc_final
cleanLocalIdx = find(inlierMask);

for k = 1:size(Q_clean,2)
    local_idx = cleanLocalIdx(k);

    % Find first camera that sees this point
    for cam = 1:ncam
        if vp_euc_final(local_idx, cam) == 1
            x = round(q_euc_final(1, local_idx, cam));
            y = round(q_euc_final(2, local_idx, cam));
            img = images{selectedViews(cam)};
            [h, w, ~] = size(img);
            x = max(1, min(w, x));
            y = max(1, min(h, y));
            colors_rgb(:, k) = double(squeeze(img(y, x, :))) / 255;
            break;
        end
    end
end

figure('Name', '3D Point Cloud - RGB Colored');
scatter3(Q_clean(1,:), Q_clean(2,:), Q_clean(3,:), 8, colors_rgb', 'filled');
axis equal; grid on;
xlabel('X'); ylabel('Y'); zlabel('Z');
title(sprintf('RGB Colored 3D Point Cloud (%d points)', size(Q_clean,2)));
view(45, 30);

%% =========================================================================
%  Summary of all reprojection errors
%% =========================================================================
fprintf('\n=============================================================\n');
fprintf(' SECTION 3: SUMMARY OF REPROJECTION ERRORS\n');
fprintf('=============================================================\n\n');

fprintf('%-45s  %-15s\n', 'Stage', 'Mean Error (px)');
fprintf('%s\n', repmat('-', 1, 62));
fprintf('%-45s  %-15.4f\n', '3.2  Initial 2-camera projective', err_init);
fprintf('%-45s  %-15.4f\n', '3.3a After resectioning (N cameras)', err_resect);
fprintf('%-45s  %-15.4f\n', '3.3b After projective BA', err_ba);
fprintf('%-45s  %-15.4f\n', '3.6  Final Euclidean reconstruction', err_euc);

fprintf('\nExpected: errors should decrease from 3.2 → 3.3b\n');
fprintf('The Euclidean error may be slightly different due to metric conversion.\n\n');

%% =========================================================================
%  Save results
%% =========================================================================
save('section3_results.mat', ...
    'P_euc', 'X3d_euc_final', 'Q_clean', 'colors_rgb', ...
    'F_init', 'F_refined', 'E', 'R_euc', 't_euc', 'K', ...
    'err_init', 'err_resect', 'err_ba', 'err_euc', ...
    'selectedViews', 'ncam', 'npts_final', 'vp_euc_final');

fprintf('Results saved to section3_results.mat\n');
fprintf('=============================================================\n');
fprintf(' SECTION 3 COMPLETE\n');
fprintf('=============================================================\n');