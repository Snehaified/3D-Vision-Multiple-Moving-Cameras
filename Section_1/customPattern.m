clear all; close all; clc;

scriptDir = fileparts(mfilename('fullpath'));

%% =========================================================================
%  Load precomputed A from Section 1 results
%% =========================================================================

fprintf('Loading precomputed intrinsic matrix A from section1_results.mat...\n');
load(fullfile(scriptDir, 'section1_results.mat'), 'A', 'imageWidth', 'imageHeight');

fx   = A(1,1);
fy   = A(2,2);
cx   = A(1,3);
cy   = A(2,3);
skew = A(1,2);

fprintf('Loaded A:\n');
disp(A);
fprintf('fx = %.4f, fy = %.4f, cx = %.4f, cy = %.4f, skew = %.6f\n\n', fx, fy, cx, cy, skew);

imgCenterX = imageWidth / 2;
imgCenterY = imageHeight / 2;
imgDiag    = sqrt(imageWidth^2 + imageHeight^2);

%% =========================================================================
%  PART 1.2: CUSTOM PHYSICAL CALIBRATION PATTERN
%% =========================================================================

fprintf('=============================================================\n');
fprintf(' PART 1.2: CUSTOM PHYSICAL CALIBRATION PATTERN\n');
fprintf('=============================================================\n\n');

% ---- Configuration for custom pattern ----
Np_custom        = 9;
widthP_custom    = 100;
numImages_custom = 5;

custom_step = 50;;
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

customFolder  = fullfile(scriptDir, 'CustomPattern_Data');
customPrefix  = 'CustomPattern_';
customExt     = '.bmp';

selectCustomPoints = 1;   % Set to 0 if already saved

pout_custom = cell(1, numImages_custom);

if selectCustomPoints
    for j = 1:numImages_custom
        filename = fullfile(customFolder, ...
            sprintf('%s%d%s', customPrefix, j, customExt));
        fprintf('Custom image %d: %s\n', j, filename);
        
        ima = imread(filename);
        ima = rot90(ima); 
        fprintf('  Click the %d points in the SAME ORDER.\n', Np_custom);
        
        pout_custom{j} = get_user_points_vmmc(ima);
        
        if size(pout_custom{j}, 2) ~= Np_custom
            error('Custom image %d: expected %d points, got %d.', ...
                j, Np_custom, size(pout_custom{j}, 2));
        end
        fprintf('  Done.\n');
    end
    save(fullfile(scriptDir, 'custom_calibration_points.mat'), 'pout_custom', 'pin_custom');
    fprintf('Custom points saved.\n\n');
else
    load(fullfile(scriptDir, 'custom_calibration_points.mat'));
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

% ---- Quantitative analysis of A' ----
fprintf('--- Quantitative Analysis of A'' ---\n\n');

aspectRatio_p   = fx_p / fy_p;
squareDev_p_pct = abs(fx_p - fy_p) / mean([fx_p, fy_p]) * 100;
offsetDist_p    = sqrt((cx_p - imgCenterX)^2 + (cy_p - imgCenterY)^2);
offsetPct_p     = offsetDist_p / (imgDiag / 2) * 100;
skewAngle_p_deg = atan(skew_p / fy_p) * 180 / pi;

fprintf('Pixel squareness:   ratio = %.6f, deviation = %.4f%%\n', aspectRatio_p, squareDev_p_pct);
fprintf('Principal point:    (%.2f, %.2f), offset = %.2f px (%.4f%%)\n', cx_p, cy_p, offsetDist_p, offsetPct_p);
fprintf('Axis orthogonality: skew angle = %.6f degrees\n\n', abs(skewAngle_p_deg));

%% =========================================================================
%  COMPARISON A vs A'
%% =========================================================================

fprintf('=============================================================\n');
fprintf(' COMPARISON: A (checkerboard) vs A'' (custom pattern)\n');
fprintf('=============================================================\n\n');

params      = {'fx', 'fy', 'cx', 'cy', 'skew'};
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
        rel_err = NaN;
    end
    fprintf('%-10s  %-14.4f  %-14.4f  %-12.4f  %-12.4f\n', ...
        params{k}, vals_A(k), vals_Aprime(k), diff_val, rel_err);
end

fprintf('\n--- Discussion ---\n');
fprintf('THEORETICAL RELATIONSHIP:\n');
fprintf('  Both A and A'' should be identical since they describe the same\n');
fprintf('  camera''s intrinsic properties. Any differences arise from:\n');
fprintf('  1. Measurement accuracy of physical pattern dimensions\n');
fprintf('  2. Manual point selection precision\n');
fprintf('  3. Number and spatial distribution of calibration points\n');
fprintf('  4. Pattern coverage across the image plane\n');
fprintf('  5. Quality of the captured images (focus, lighting)\n\n');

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
fprintf(' SECTION 1.2 COMPLETE\n');
fprintf('=============================================================\n');

save(fullfile(scriptDir, 'section1_custom_results.mat'), 'A', 'A_prime', 'imageWidth', 'imageHeight', 'rperr_custom', 'pin_custom', 'pout_custom');
fprintf('Results saved to section1_custom_results.mat\n');