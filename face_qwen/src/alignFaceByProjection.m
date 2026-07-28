function aligned = alignFaceByProjection(faceGray)
% ALIGNFACEBYPROJECTION 灰度投影法人脸配准
%
% 原理：在人脸图像的上半部分（眼睛所在区域），
%   通过水平灰度投影（对每行求和）找到眼睛所在的行位置，
%   再通过垂直灰度投影（对每列求和）定位左右眼的列位置，
%   计算两眼的旋转角度并进行校正。
%
% 线性代数：投影本质是矩阵的行/列求和运算（降维操作）

    [h, w] = size(faceGray);
    aligned = faceGray;

    % 眼睛通常位于人脸的上1/3区域
    eyeRegionH = round(h * 0.4);
    if eyeRegionH < 5
        return;  % 图像太小，跳过配准
    end
    eyeRegion = double(faceGray(1:eyeRegionH, :));

    % ---- 水平投影：对每行求和，找到眼睛所在的行 ----
    % 眼睛区域较暗，行求和值会出现局部最小值
    rowProfile = sum(eyeRegion, 2);

    % 平滑处理，减少噪声
    winSize = max(3, round(eyeRegionH / 8));
    kernel = ones(winSize, 1) / winSize;
    smoothProfile = conv(rowProfile, kernel, 'same');

    % 排除最上面几行（可能是头发/额头边缘）
    startRow = max(1, round(eyeRegionH * 0.15));
    endRow = min(eyeRegionH, round(eyeRegionH * 0.85));
    searchProfile = smoothProfile(startRow:endRow);

    if isempty(searchProfile)
        return;
    end

    % 找到最小值位置（最暗的行 = 眼睛所在行）
    [~, relEyeRow] = min(searchProfile);
    eyeRow = startRow + relEyeRow - 1;

    % ---- 垂直投影：在眼睛行附近的带状区域对每列求和 ----
    % 找到左右眼的列位置
    bandHalf = max(1, round(h * 0.05));
    r1 = max(1, eyeRow - bandHalf);
    r2 = min(eyeRegionH, eyeRow + bandHalf);
    eyeBand = double(faceGray(r1:r2, :));
    colProfile = sum(eyeBand, 1);  % 1×w 向量

    % 平滑列投影
    winSizeH = max(3, round(w / 12));
    kernelH = ones(1, winSizeH) / winSizeH;
    smoothCol = conv(colProfile(:), kernelH(:), 'same');

    % 在左右两半分别找眼睛（列方向最小值）
    midCol = round(w / 2);

    leftProfile  = smoothCol(1:midCol);
    rightProfile = smoothCol(midCol+1:end);

    if isempty(leftProfile) || isempty(rightProfile)
        return;
    end

    [~, leftEyeCol]  = min(leftProfile);
    [~, rightEyeRel] = min(rightProfile);
    rightEyeCol = midCol + rightEyeRel;

    % 左右眼坐标
    leftEye  = [leftEyeCol,  eyeRow];   % [x, y]
    rightEye = [rightEyeCol, eyeRow];   % [x, y]

    % ---- 计算旋转角度 ----
    dx = rightEye(1) - leftEye(1);
    dy = rightEye(2) - leftEye(2);

    if dx < 3  % 两眼距离太近，可能是误检
        return;
    end

    angle = atand(dy / dx);

    % 仅当倾斜角度超过2度时才校正
    if abs(angle) > 2
        center = round((leftEye + rightEye) / 2);
        aligned = imrotate(faceGray, -angle, 'bilinear', 'crop');
    end
end
