clear all; close all; clc;
%% =========================================================================
%  3D Vision for Multiple and Moving Cameras (2025/26) - Lab Evaluation
%  SECTION 1: Obtention of the intrinsic parameters of a camera
%
%  This script performs:
%    Part 1.1 - Checkerboard calibration (screen pattern)
%    Part 1.2 - Custom physical calibration pattern
%    Quantitative analysis of intrinsic parameters
% =========================================================================

%% ===================== USER CONFIGURATION ================================
% --- MODIFY THESE VALUES FOR YOUR SETUP ---

% Checkerboard parameters
Np        = 9;          % Number of calibration points (3x3 grid)
widthP    = 180;        % Physical width of checkerboard on screen in mm
                        % >>> MEASURE THIS WITH A RULER! <<<
numImages = 5;          % Number of calibration images captured

% Image folder and naming convention
imageFolder = 'FixedCamera_Data';
imagePrefix = 'PatternImage_Orientation_';
imageExt    = '.bmp';

% Set to 1 to interactively select points, 0 to load saved points
selectPoints = 1;

% Image resolution (will be read from first image, but you can override)
% imageWidth  = 1280;
% imageHeight = 720;

%% =========================================================================
%  PART 1.1: CHECKERBOARD CALIBRATION (Screen Pattern)
%% =========================================================================

fprintf('=============================================================\n');
fprintf(' PART 1.1: CHECKERBOARD CALIBRATION\n');
fprintf('=============================================================\n\n');

%% STEP 1: Extract world points from checkerboard
fprintf('--- Step 1: Extracting world calibration points ---\n');

[pin, ima_pattern] = get_real_points_checkerboard_vmmc(Np, widthP, 1);
pin = pin';                       % 2 x Np (each column is [x; y] in mm)
M   = [pin; ones(1, size(pin,2))]; % 3 x Np homogeneous coords

fprintf('Checkerboard: %d x %d squares, physical size = %d mm\n', 8, 8, widthP);
fprintf('Selected %d calibration points (world coordinates in mm).\n', Np);
fprintf('(Display checkerboard_1080.png or checkerboard_1080_labeled.png full-screen for image capture)\n\n');

%% STEP 2: Read images and select corresponding points
fprintf('--- Step 2: Selecting image points ---\n');

pout = cell(1, numImages);

% Read first image to get resolution
firstImg = imread(fullfile(imageFolder, ...
    [imagePrefix '1' imageExt]));
[imageHeight, imageWidth, ~] = size(firstImg);
fprintf('Image resolution: %d x %d pixels\n\n', imageWidth, imageHeight);

if selectPoints
    for j = 1:numImages
        filename = fullfile(imageFolder, ...
            sprintf('%s%d%s', imagePrefix, j, imageExt));
        fprintf('Image %d: %s\n', j, filename);
        
        ima = imread(filename);
        fprintf('  Click the %d corners in the SAME ORDER as the pattern.\n', Np);
        fprintf('  Left-click each point, right-click to finish.\n');
        
        pout{j} = get_user_points_vmmc(ima);
        
        if size(pout{j}, 2) ~= Np
            error('Image %d: expected %d points, got %d.', j, Np, size(pout{j},2));
        end
        fprintf('  Done (%d points selected).\n\n', Np);
    end
    
    % Save points so you don't have to re-click every run
    save('calibration_points.mat', 'pout', 'pin', 'imageWidth', 'imageHeight');
    fprintf('Points saved to calibration_points.mat\n\n');
else
    load('calibration_points.mat');
    fprintf('Loaded saved points from calibration_points.mat\n\n');
end

%% STEP 3: Compute homographies (linear SVD)
fprintf('--- Step 3: Computing homographies (linear) ---\n');

H = cell(1, numImages);

for j = 1:numImages
    H{j} = homography_solve_vmmc(pin, pout{j});
    H{j} = H{j} ./ H{j}(3,3);
    
    fprintf('H_%d:\n', j);
    disp(H{j});
end

%% STEP 4: Reprojection error (before refinement)
fprintf('--- Step 4: Reprojection errors (before refinement) ---\n');

errBefore = zeros(1, numImages);
for j = 1:numImages
    m_est = H{j} * M;
    m_est = m_est ./ m_est(3,:);
    
    errorVec     = pout{j} - m_est(1:2,:);
    errorPerPt   = sqrt(sum(errorVec.^2, 1));
    errBefore(j) = mean(errorPerPt);
    
    fprintf('Image %d:  Mean = %.4f px,  Max = %.4f px\n', ...
        j, mean(errorPerPt), max(errorPerPt));
end
fprintf('Overall mean (before): %.4f px\n\n', mean(errBefore));

%% STEP 5: Visualize reprojection (before refinement)
fprintf('--- Step 5: Reprojection visualization ---\n');

for j = 1:numImages
    filename = fullfile(imageFolder, ...
        sprintf('%s%d%s', imagePrefix, j, imageExt));
    ima = imread(filename);
    
    m_est = H{j} * M;
    m_est = m_est ./ m_est(3,:);
    
    figure('Name', sprintf('Reprojection - Image %d', j));
    imshow(ima); hold on;
    plot(pout{j}(1,:), pout{j}(2,:), 'ro', 'MarkerSize', 10, 'LineWidth', 2);
    plot(m_est(1,:),   m_est(2,:),   'b+', 'MarkerSize', 10, 'LineWidth', 2);
    legend('Selected (ground truth)', 'Reprojected (H)', 'Location', 'best');
    title(sprintf('Reprojection Check - Image %d (Mean err = %.2f px)', ...
        j, errBefore(j)));
    hold off;
end

%% STEP 6: Refine homographies (Levenberg-Marquardt)
fprintf('\n--- Step 6: Refining homographies (LM) ---\n');

H_refined = cell(1, numImages);
rperr     = zeros(1, numImages);

for j = 1:numImages
    [H_refined{j}, rperr(j)] = homography_refine_vmmc(pin, pout{j}, H{j});
    H_refined{j} = H_refined{j} ./ H_refined{j}(3,3);
    
    fprintf('Image %d:  Refined error = %.6f px  (was %.4f px)\n', ...
        j, rperr(j), errBefore(j));
end
fprintf('Overall mean (after):  %.6f px\n\n', mean(rperr));

%% STEP 7: Pattern overlay using refined homographies
fprintf('--- Step 7: Pattern overlay visualization ---\n');

gridN = 40;
[Xg, Yg] = meshgrid(linspace(0, widthP, gridN), ...
                     linspace(0, widthP, gridN));
world_pts = [Xg(:)'; Yg(:)'; ones(1, numel(Xg))];

for j = 1:numImages
    filename = fullfile(imageFolder, ...
        sprintf('%s%d%s', imagePrefix, j, imageExt));
    ima = imread(filename);
    
    proj = H_refined{j} * world_pts;
    proj = proj ./ proj(3,:);
    
    figure('Name', sprintf('Overlay - Image %d', j));
    imshow(ima); hold on;
    plot(proj(1,:), proj(2,:), 'g.', 'MarkerSize', 3);
    title(sprintf('Pattern Overlay - Image %d', j));
    hold off;
end

%% STEP 8: Extract intrinsic matrix A (Zhang's method)
fprintf('--- Step 8: Intrinsic parameters via Zhang''s method ---\n\n');

% Show convergence with increasing number of homographies
fprintf('Convergence study (refined homographies):\n');
fprintf('%-6s  %-12s  %-12s  %-12s  %-12s  %-12s\n', ...
    'nH', 'fx', 'fy', 'u0', 'v0', 'skew_angle');

for nH = 3:numImages
    A_temp = internal_parameters_solve_vmmc(H_refined(1:nH));
    
    fx_t    = A_temp(1,1);
    fy_t    = A_temp(2,2);
    u0_t    = A_temp(1,3);
    v0_t    = A_temp(2,3);
    gamma_t = A_temp(1,2);
    angle_t = atan(gamma_t / fy_t) * 180/pi;
    
    fprintf('%-6d  %-12.4f  %-12.4f  %-12.4f  %-12.4f  %-12.6f\n', ...
        nH, fx_t, fy_t, u0_t, v0_t, angle_t);
end

% Final intrinsic matrix using ALL refined homographies
A = internal_parameters_solve_vmmc(H_refined);

fprintf('\n========================================\n');
fprintf(' FINAL INTRINSIC MATRIX A (checkerboard)\n');
fprintf('========================================\n');
disp(A);

fx    = A(1,1);
fy    = A(2,2);
cx    = A(1,3);
cy    = A(2,3);
skew  = A(1,2);

fprintf('fx   = %.4f pixels\n', fx);
fprintf('fy   = %.4f pixels\n', fy);
fprintf('cx   = %.4f pixels\n', cx);
fprintf('cy   = %.4f pixels\n', cy);
fprintf('skew = %.6f\n\n', skew);

% Also compute with non-refined homographies for comparison
A_unref = internal_parameters_solve_vmmc(H);
fprintf('Intrinsic matrix A (NON-refined homographies) for comparison:\n');
disp(A_unref);

%% STEP 9: Compute extrinsic parameters
fprintf('--- Step 9: Extrinsic parameters ---\n');

[R_ext, T_ext] = external_parameters_solve_vmmc(A, H_refined);

for j = 1:numImages
    fprintf('\nOrientation %d:\n', j);
    fprintf('  R = \n');
    disp(R_ext{j});
    fprintf('  t = [%.4f, %.4f, %.4f]\n', T_ext{j}(1), T_ext{j}(2), T_ext{j}(3));
end

%% =========================================================================
%  STEP 10: QUANTITATIVE ANALYSIS OF INTRINSIC PARAMETERS
%% =========================================================================

fprintf('\n=============================================================\n');
fprintf(' QUANTITATIVE ANALYSIS OF INTRINSIC PARAMETERS\n');
fprintf('=============================================================\n\n');

% ---- ANALYSIS 1: Pixel Squareness ----
fprintf('---------- ANALYSIS 1: Pixel Squareness ----------\n\n');

aspectRatio   = fx / fy;
squareDev_pct = abs(fx - fy) / mean([fx, fy]) * 100;

fprintf('fx = %.4f pixels\n', fx);
fprintf('fy = %.4f pixels\n', fy);
fprintf('Aspect ratio (fx/fy) = %.6f\n', aspectRatio);
fprintf('Deviation from square = %.4f%%\n\n', squareDev_pct);

if squareDev_pct < 1
    fprintf('INTERPRETATION: Pixels are very nearly square (< 1%% deviation).\n');
    fprintf('  This is expected for modern digital cameras with square sensor\n');
    fprintf('  elements. The small deviation is within calibration noise.\n');
elseif squareDev_pct < 5
    fprintf('INTERPRETATION: Pixels show a moderate deviation from square (%.2f%%).\n', squareDev_pct);
    fprintf('  This could be due to slight sensor manufacturing tolerances\n');
    fprintf('  or calibration noise from manual point selection.\n');
else
    fprintf('INTERPRETATION: Significant deviation from square pixels (%.2f%%).\n', squareDev_pct);
    fprintf('  This may indicate a non-standard camera sensor or measurement\n');
    fprintf('  error in the calibration process. Verify point selections.\n');
end
fprintf('\n');

% ---- ANALYSIS 2: Principal Point Coincidence ----
fprintf('---------- ANALYSIS 2: Principal Point vs Image Center ----------\n\n');

imgCenterX = imageWidth / 2;
imgCenterY = imageHeight / 2;
imgDiag    = sqrt(imageWidth^2 + imageHeight^2);

offsetX    = cx - imgCenterX;
offsetY    = cy - imgCenterY;
offsetDist = sqrt(offsetX^2 + offsetY^2);
offsetPct  = offsetDist / (imgDiag / 2) * 100;

fprintf('Image dimensions:     %d x %d pixels\n', imageWidth, imageHeight);
fprintf('Image center:         (%.2f, %.2f)\n', imgCenterX, imgCenterY);
fprintf('Principal point:      (%.2f, %.2f)\n', cx, cy);
fprintf('Offset (dx, dy):      (%.2f, %.2f) pixels\n', offsetX, offsetY);
fprintf('Euclidean distance:   %.2f pixels\n', offsetDist);
fprintf('Relative offset:      %.4f%% of half-diagonal\n\n', offsetPct);

if offsetPct < 2
    fprintf('INTERPRETATION: The principal point is very close to the image\n');
    fprintf('  center (< 2%% of half-diagonal). This is typical for consumer\n');
    fprintf('  cameras where the optical axis is well-centered on the sensor.\n');
elseif offsetPct < 5
    fprintf('INTERPRETATION: The principal point has a moderate offset (%.2f%%).\n', offsetPct);
    fprintf('  This can occur due to slight lens misalignment or manufacturing\n');
    fprintf('  tolerances. The offset is within acceptable bounds.\n');
else
    fprintf('INTERPRETATION: The principal point is significantly off-center (%.2f%%).\n', offsetPct);
    fprintf('  Consider re-checking the calibration or the physical setup.\n');
end
fprintf('\n');

% ---- ANALYSIS 3: Axis Orthogonality ----
fprintf('---------- ANALYSIS 3: Axis Orthogonality ----------\n\n');

skewAngle_rad = atan(skew / fy);
skewAngle_deg = skewAngle_rad * 180 / pi;

fprintf('Skew parameter (gamma):  %.6f\n', skew);
fprintf('fy:                      %.4f\n', fy);
fprintf('Angle deviation:         %.6f degrees\n', abs(skewAngle_deg));
fprintf('Effective axis angle:    %.6f degrees (ideal = 90)\n\n', 90 - skewAngle_deg);

if abs(skewAngle_deg) < 0.5
    fprintf('INTERPRETATION: The image axes are essentially orthogonal\n');
    fprintf('  (deviation < 0.5 degrees). Modern CMOS/CCD sensors have\n');
    fprintf('  extremely regular pixel grids, making the skew negligible.\n');
elseif abs(skewAngle_deg) < 2
    fprintf('INTERPRETATION: Slight non-orthogonality detected (%.4f degrees).\n', abs(skewAngle_deg));
    fprintf('  This is within typical manufacturing tolerances and does not\n');
    fprintf('  significantly impact reconstruction quality.\n');
else
    fprintf('INTERPRETATION: Notable non-orthogonality (%.4f degrees).\n', abs(skewAngle_deg));
    fprintf('  This is unusual for modern cameras. Verify calibration accuracy.\n');
end
fprintf('\n');

% ---- Summary Table ----
fprintf('===================== SUMMARY TABLE =====================\n');
fprintf('%-30s  %-20s  %-15s\n', 'Metric', 'Value', 'Quality');
fprintf('---------------------------------------------------------\n');

if squareDev_pct < 1, sq_q = 'Excellent'; 
elseif squareDev_pct < 5, sq_q = 'Good'; 
else, sq_q = 'Check'; end

if offsetPct < 2, pp_q = 'Excellent'; 
elseif offsetPct < 5, pp_q = 'Good'; 
else, pp_q = 'Check'; end

if abs(skewAngle_deg) < 0.5, ax_q = 'Excellent'; 
elseif abs(skewAngle_deg) < 2, ax_q = 'Good'; 
else, ax_q = 'Check'; end

fprintf('%-30s  %-20s  %-15s\n', 'Pixel squareness (fx/fy)', ...
    sprintf('%.6f (%.2f%% dev)', aspectRatio, squareDev_pct), sq_q);
fprintf('%-30s  %-20s  %-15s\n', 'Principal pt offset', ...
    sprintf('%.2f px (%.2f%%)', offsetDist, offsetPct), pp_q);
fprintf('%-30s  %-20s  %-15s\n', 'Axis orthogonality', ...
    sprintf('%.4f deg deviation', abs(skewAngle_deg)), ax_q);
fprintf('%-30s  %-20s\n', 'Mean reproj. error (refined)', ...
    sprintf('%.4f px', mean(rperr)));
fprintf('=========================================================\n\n');


%% =========================================================================
%  PART 1.2: CUSTOM PHYSICAL CALIBRATION PATTERN
%% =========================================================================

fprintf('=============================================================\n');
fprintf(' PART 1.2: CUSTOM PHYSICAL CALIBRATION PATTERN\n');
fprintf('=============================================================\n\n');

% ---- Configuration for custom pattern ----
% >>> MODIFY THESE FOR YOUR CUSTOM PATTERN <<<
%
% RATIONALE (include in your report):
%   Describe what pattern you chose (e.g., a printed grid of dots on A4
%   paper, corners of floor tiles, a poster with identifiable landmarks)
%   and why. Discuss the number of points, their spatial distribution,
%   and how you measured their physical positions.
%
% EXAMPLE: If you printed a 3x3 grid of dots on A4 paper and measured
% their positions with a ruler:

Np_custom        = 9;           % Number of calibration points
widthP_custom    = 200;         % Physical width of pattern in mm
numImages_custom = 5;           % Number of images captured

% Custom pattern world points (in mm)
% >>> REPLACE with your measured positions <<<
% These are example values for a 3x3 grid on a 200mm x 200mm pattern
custom_step = widthP_custom / (sqrt(Np_custom) - 1);
pin_custom = zeros(2, Np_custom);
idx = 1;
for row = 0:(sqrt(Np_custom)-1)
    for col = 0:(sqrt(Np_custom)-1)
        pin_custom(:, idx) = [col * custom_step; row * custom_step];
        idx = idx + 1;
    end
end

M_custom = [pin_custom; ones(1, Np_custom)];

fprintf('Custom pattern: %d points, physical size = %d mm\n', Np_custom, widthP_custom);
fprintf('World points (mm):\n');
disp(pin_custom);

% Image folder for custom pattern
customFolder  = 'CustomPattern_Data';
customPrefix  = 'CustomPattern_';
customExt     = '.bmp';    % or .jpg, .png depending on your camera

% ---- Select points in custom pattern images ----
selectCustomPoints = 1;   % Set to 0 if already saved

pout_custom = cell(1, numImages_custom);

if selectCustomPoints
    for j = 1:numImages_custom
        filename = fullfile(customFolder, ...
            sprintf('%s%d%s', customPrefix, j, customExt));
        fprintf('Custom image %d: %s\n', j, filename);
        
        ima = imread(filename);
        fprintf('  Click the %d points in the SAME ORDER.\n', Np_custom);
        
        pout_custom{j} = get_user_points_vmmc(ima);
        
        if size(pout_custom{j}, 2) ~= Np_custom
            error('Custom image %d: expected %d points, got %d.', ...
                j, Np_custom, size(pout_custom{j}, 2));
        end
        fprintf('  Done.\n');
    end
    save('custom_calibration_points.mat', 'pout_custom', 'pin_custom');
    fprintf('Custom points saved.\n\n');
else
    load('custom_calibration_points.mat');
    fprintf('Loaded saved custom points.\n\n');
end

% ---- Compute and refine homographies for custom pattern ----
H_custom         = cell(1, numImages_custom);
H_custom_refined = cell(1, numImages_custom);
rperr_custom     = zeros(1, numImages_custom);

for j = 1:numImages_custom
    H_custom{j} = homography_solve_vmmc(pin_custom, pout_custom{j});
    H_custom{j} = H_custom{j} ./ H_custom{j}(3,3);
    
    [H_custom_refined{j}, rperr_custom(j)] = ...
        homography_refine_vmmc(pin_custom, pout_custom{j}, H_custom{j});
    H_custom_refined{j} = H_custom_refined{j} ./ H_custom_refined{j}(3,3);
    
    fprintf('Custom image %d: refined error = %.6f px\n', j, rperr_custom(j));
end
fprintf('Custom overall mean error: %.6f px\n\n', mean(rperr_custom));

% ---- Extract intrinsic matrix A' from custom pattern ----
A_prime = internal_parameters_solve_vmmc(H_custom_refined);

fprintf('========================================\n');
fprintf(' INTRINSIC MATRIX A'' (custom pattern)\n');
fprintf('========================================\n');
disp(A_prime);

fx_p   = A_prime(1,1);
fy_p   = A_prime(2,2);
cx_p   = A_prime(1,3);
cy_p   = A_prime(2,3);
skew_p = A_prime(1,2);

fprintf('fx''   = %.4f pixels\n', fx_p);
fprintf('fy''   = %.4f pixels\n', fy_p);
fprintf('cx''   = %.4f pixels\n', cx_p);
fprintf('cy''   = %.4f pixels\n', cy_p);
fprintf('skew'' = %.6f\n\n', skew_p);

% ---- Quantitative analysis of A' (same 3 aspects) ----
fprintf('--- Quantitative Analysis of A'' ---\n\n');

aspectRatio_p   = fx_p / fy_p;
squareDev_p_pct = abs(fx_p - fy_p) / mean([fx_p, fy_p]) * 100;
offsetDist_p    = sqrt((cx_p - imgCenterX)^2 + (cy_p - imgCenterY)^2);
offsetPct_p     = offsetDist_p / (imgDiag / 2) * 100;
skewAngle_p_deg = atan(skew_p / fy_p) * 180 / pi;

fprintf('Pixel squareness:  ratio = %.6f, deviation = %.4f%%\n', ...
    aspectRatio_p, squareDev_p_pct);
fprintf('Principal point:   (%.2f, %.2f), offset = %.2f px (%.4f%%)\n', ...
    cx_p, cy_p, offsetDist_p, offsetPct_p);
fprintf('Axis orthogonality: skew angle = %.6f degrees\n\n', abs(skewAngle_p_deg));

%% =========================================================================
%  STEP 11: COMPARISON A vs A'
%% =========================================================================

fprintf('=============================================================\n');
fprintf(' COMPARISON: A (checkerboard) vs A'' (custom pattern)\n');
fprintf('=============================================================\n\n');

% Element-wise comparison
params = {'fx', 'fy', 'cx', 'cy', 'skew'};
vals_A      = [fx,   fy,   cx,   cy,   skew];
vals_Aprime = [fx_p, fy_p, cx_p, cy_p, skew_p];

fprintf('%-10s  %-14s  %-14s  %-12s  %-12s\n', ...
    'Param', 'A (checker)', 'A'' (custom)', 'Difference', 'Rel.Err (%)');
fprintf('-------------------------------------------------------------------\n');

for k = 1:numel(params)
    diff_val = vals_Aprime(k) - vals_A(k);
    if abs(vals_A(k)) > 1e-6
        rel_err = abs(diff_val) / abs(vals_A(k)) * 100;
    else
        rel_err = NaN; % skew may be near zero
    end
    fprintf('%-10s  %-14.4f  %-14.4f  %-12.4f  %-12.4f\n', ...
        params{k}, vals_A(k), vals_Aprime(k), diff_val, rel_err);
end

fprintf('\n');
fprintf('--- Discussion ---\n');
fprintf('THEORETICAL RELATIONSHIP:\n');
fprintf('  Both A and A'' should be identical since they describe the same\n');
fprintf('  camera''s intrinsic properties. Any differences arise from:\n');
fprintf('  1. Measurement accuracy of physical pattern dimensions\n');
fprintf('  2. Manual point selection precision\n');
fprintf('  3. Number and spatial distribution of calibration points\n');
fprintf('  4. Pattern coverage across the image plane\n');
fprintf('  5. Quality of the captured images (focus, lighting)\n\n');

% Compute overall agreement metric
mean_rel_err = nanmean(abs(vals_Aprime(1:4) - vals_A(1:4)) ./ abs(vals_A(1:4)) * 100);
fprintf('Mean relative error (fx, fy, cx, cy): %.4f%%\n', mean_rel_err);

if mean_rel_err < 2
    fprintf('CONCLUSION: A and A'' agree well (< 2%% mean relative error).\n');
    fprintf('  Both calibrations are consistent and trustworthy.\n');
elseif mean_rel_err < 5
    fprintf('CONCLUSION: Moderate agreement between A and A'' (%.2f%%).\n', mean_rel_err);
    fprintf('  Differences are likely due to measurement accuracy of the\n');
    fprintf('  custom pattern. The checkerboard calibration is likely more\n');
    fprintf('  reliable due to its regular, precisely known geometry.\n');
else
    fprintf('CONCLUSION: Notable disagreement between A and A'' (%.2f%%).\n', mean_rel_err);
    fprintf('  Review the custom pattern measurements and point selections.\n');
    fprintf('  The checkerboard result should be preferred for Sections 2-3.\n');
end

fprintf('\n');
fprintf('=============================================================\n');
fprintf(' SECTION 1 COMPLETE\n');
fprintf(' Use A for Sections 2 and 3.\n');
fprintf('=============================================================\n');

% Save final results for use in subsequent sections
save('section1_results.mat', 'A', 'A_prime', 'H_refined', 'R_ext', 'T_ext', ...
    'imageWidth', 'imageHeight', 'rperr', 'pin', 'pout');
fprintf('Results saved to section1_results.mat\n');