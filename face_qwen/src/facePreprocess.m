function [result, steps] = facePreprocess(imgPath, targetSize, detector)
% FACEPREPROCESS 人脸预处理流水线
%
% 流水线: 原始图像 → 人脸检测 → 裁剪 → 灰度变换 → 尺寸归一化 → 直方图均衡化 → 人脸配准
%
% 输入:
%   imgPath    - 图像文件路径，或已读取的图像矩阵 (h×w×3)
%   targetSize - (可选) 目标尺寸 [h, w]，默认 [128, 128]
%   detector   - (可选) vision.CascadeObjectDetector 对象，复用避免重复创建
%
% 输出:
%   result - 预处理后的图像矩阵 (h×w, 灰度, uint8)
%   steps  - 结构体，存储每一步的处理结果（用于分步演示）
%     .original    - 原始图像
%     .detected    - 人脸检测后（带标注框的图像）
%     .cropped     - 裁剪后的人脸区域
%     .gray        - 灰度图像
%     .resized     - 归一化尺寸后的图像
%     .equalized   - 直方图均衡化后的图像
%     .aligned     - 配准后的最终图像
%     .faceBox     - 人脸检测框 [x, y, w, h]
%     .detected_ok - 人脸检测是否成功
%     .warning_msg - 警告信息（检测失败时）
%
% 线性代数知识点：
%   图像是像素矩阵，预处理本质是对矩阵进行一系列线性/非线性变换。
%   灰度变换将3通道矩阵降为单通道，降低数据维度。
%   直方图均衡化通过累积分布函数变换，使像素值分布更均匀。

    if nargin < 2 || isempty(targetSize)
        targetSize = [128, 128];
    end

    % 初始化步骤记录
    steps = struct();
    steps.warning_msg = '';
    steps.detected_ok = true;

    % ---- 读取图像 ----
    if ischar(imgPath) || isstring(imgPath)
        img = imread(imgPath);
    else
        img = imgPath;
    end
    steps.original = img;

    % ---- 步骤1: 人脸检测 ----
    % 使用 Viola-Jones 级联分类器 (vision.CascadeObjectDetector)
    if nargin < 3 || isempty(detector)
        detector = vision.CascadeObjectDetector('FrontalFaceCART', ...
            'MergeThreshold', 5, 'MinSize', [30, 30]);
    end

    grayForDetect = img;
    if size(img, 3) == 3
        grayForDetect = rgb2gray(img);
    end

    bbox = step(detector, grayForDetect);

    if ~isempty(bbox)
        % 取最大的人脸框（按面积）
        areas = bbox(:,3) .* bbox(:,4);
        [~, maxIdx] = max(areas);
        faceBox = bbox(maxIdx, :);
        steps.faceBox = faceBox;

        % 适当扩展margin（10%），避免裁剪过紧
        margin = round(max(faceBox(3), faceBox(4)) * 0.1);
        x1 = max(1, faceBox(1) - margin);
        y1 = max(1, faceBox(2) - margin);
        x2 = min(size(img,2), faceBox(1) + faceBox(3) + margin - 1);
        y2 = min(size(img,1), faceBox(2) + faceBox(4) + margin - 1);

        % 在检测图像上画框（用于展示）
        detectedImg = insertShape(img, 'Rectangle', faceBox, ...
            'Color', 'green', 'LineWidth', 3);
        steps.detected = detectedImg;

        % ---- 步骤2: 裁剪人脸区域 ----
        if size(img, 3) == 3
            cropped = img(y1:y2, x1:x2, :);
        else
            cropped = img(y1:y2, x1:x2);
        end
        steps.cropped = cropped;
    else
        % C-04决策：检测失败时用原图代替，记录警告
        steps.faceBox = [];
        steps.detected_ok = false;
        steps.warning_msg = '人脸检测失败，使用原图直接处理';

        % 在原图上画红色提示框
        detectedImg = insertShape(img, 'Rectangle', ...
            [1, 1, size(img,2), size(img,1)], 'Color', 'red', 'LineWidth', 2);
        steps.detected = detectedImg;
        steps.cropped = img;

        if size(img, 3) == 3
            cropped = img;
        else
            cropped = img;
        end
    end

    % ---- 步骤3: 灰度变换 ----
    % rgb2gray: 将3通道彩色图转为单通道灰度图
    % 线性变换: gray = 0.2989*R + 0.5870*G + 0.1140*B
    if size(cropped, 3) == 3
        grayImg = rgb2gray(cropped);
    else
        grayImg = cropped;
    end
    steps.gray = grayImg;

    % ---- 步骤4: 尺寸归一化 ----
    % imresize: 将不同尺寸的人脸统一缩放到 targetSize
    % 消除尺度差异，使所有样本在相同维度下比较
    resizedImg = imresize(grayImg, targetSize, 'bicubic');
    steps.resized = resizedImg;

    % ---- 步骤5: 直方图均衡化 ----
    % histeq: 增强对比度，减少光照差异的影响
    equalizedImg = histeq(resizedImg);
    steps.equalized = equalizedImg;

    % ---- 步骤6: 人脸配准 ----
    % C-03决策：灰度投影法定位双眼，计算旋转角度校正
    if steps.detected_ok && ~isempty(steps.faceBox)
        alignedImg = alignFaceByProjection(resizedImg);
    else
        % 检测失败时跳过配准
        alignedImg = resizedImg;
    end
    steps.aligned = alignedImg;

    % 最终结果：直方图均衡化后的配准图像
    result = alignedImg;
end
