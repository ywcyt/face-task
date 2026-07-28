classdef FacePreprocessor < handle
    % FacePreprocessor 人脸预处理流水线类
    % 流水线：原始图像 → 人脸检测 → 裁剪 → 灰度化 → 尺寸归一化(64×64) → 直方图均衡化 → 对齐校正
    %
    % 属性：
    %   targetSize - 目标图像大小，默认 [64, 64]
    %   detector   - Viola-Jones 级联检测器
    %
    % 方法：
    %   detectFace          - 人脸检测（返回带20%边距的边界框）
    %   cropFace            - 裁剪人脸区域
    %   convertToGrayscale  - 灰度化
    %   normalizeSize       - 尺寸归一化
    %   equalizeHistogram   - 直方图均衡化
    %   alignFace           - 基于图像矩的旋转校正
    %   preprocessSingle    - 单张图像全流水线处理
    %   preprocessBatch     - 批量处理（带进度回调）

    % ==================== 公有属性 ====================
    properties
        targetSize (1,2) double {mustBePositive, mustBeInteger} = [64, 64]
    end

    properties (SetAccess = immutable)
        detector
    end

    % ==================== 构造方法 ====================
    methods
        function obj = FacePreprocessor(targetSize)
            % FacePreprocessor 构造函数
            %   obj = FacePreprocessor()             使用默认[64,64]
            %   obj = FacePreprocessor([h, w])       指定目标尺寸
            %
            % 输入：
            %   targetSize - 可选，1×2 正整数向量 [高度, 宽度]
            %
            % 初始化 Viola-Jones 人脸检测级联分类器（FrontalFaceCART 模型）

            if nargin > 0
                obj.targetSize = targetSize;
            end

            % 创建 Viola-Jones 级联检测器，使用正脸CART模型（速度快、精度较高）
            obj.detector = vision.CascadeObjectDetector('FrontalFaceCART');
        end
    end

    % ==================== 公有方法 ====================
    methods (Access = public)

        function bbox = detectFace(obj, img)
            % detectFace 使用 Viola-Jones 算法检测人脸
            %   bbox = obj.detectFace(img)
            %
            % 输入：
            %   img  - 输入图像（灰度或彩色）
            %
            % 输出：
            %   bbox - 1×4 向量 [x, y, width, height]，外扩20%后的人脸边界框
            %         若检测失败，返回空矩阵 []
            %
            % 说明：
            %   检测到人脸后，在原始边界框基础上向外扩展20%作为安全边距，
            %   确保额头、下巴等边缘区域不被裁切，同时裁剪坐标被限制在图像范围内。

            % 输入校验
            if isempty(img)
                bbox = [];
                return;
            end

            % 如果输入是彩色图像，先转为灰度再检测（检测器要求单通道）
            if size(img, 3) == 3
                grayImg = rgb2gray(img);
            else
                grayImg = img;
            end

            try
                % 执行 Viola-Jones 检测
                rawBbox = obj.detector.step(grayImg);

                % 判断是否检测到人脸
                if isempty(rawBbox)
                    bbox = [];
                    return;
                end

                % 取检测到的第一个（置信度最高的）人脸
                rawBbox = rawBbox(1, :);
                x = rawBbox(1);
                y = rawBbox(2);
                w = rawBbox(3);
                h = rawBbox(4);

                % 外扩20%边距
                marginX = round(0.2 * w);
                marginY = round(0.2 * h);
                newX = x - marginX;
                newY = y - marginY;
                newW = w + 2 * marginX;
                newH = h + 2 * marginY;

                % 获取图像尺寸，将边界框限制在图像范围内
                [imgH, imgW, ~] = size(img);

                % 裁剪坐标不能超出图像边界
                newX = max(1, newX);
                newY = max(1, newY);

                % 宽度和高度不能超出图像右/下边界
                if newX + newW - 1 > imgW
                    newW = imgW - newX + 1;
                end
                if newY + newH - 1 > imgH
                    newH = imgH - newY + 1;
                end

                bbox = [newX, newY, newW, newH];

            catch ME
                % 检测过程抛出异常则返回空，由上层处理
                warning('FacePreprocessor:detectFailed', ...
                    '人脸检测失败: %s', ME.message);
                bbox = [];
            end
        end


        function faceImg = cropFace(obj, img, bbox)
            % cropFace 根据边界框裁剪人脸区域
            %   faceImg = obj.cropFace(img, bbox)
            %
            % 输入：
            %   img  - 原始输入图像
            %   bbox - 1×4 边界框 [x, y, width, height]
            %
            % 输出：
            %   faceImg - 裁剪后的人脸子图像
            %
            % 说明：
            %   若 bbox 为空或无效，返回原始图像（降级处理）。

            % 输入校验：bbox为空或无效时返回原图
            if isempty(bbox) || length(bbox) ~= 4 || any(bbox <= 0)
                faceImg = img;
                return;
            end

            x = round(bbox(1));
            y = round(bbox(2));
            w = round(bbox(3));
            h = round(bbox(4));

            % 边界保护：确保索引不越界
            [imgH, imgW, ~] = size(img);
            x = max(1, min(x, imgW));
            y = max(1, min(y, imgH));

            if x + w - 1 > imgW
                w = imgW - x + 1;
            end
            if y + h - 1 > imgH
                h = imgH - y + 1;
            end

            faceImg = img(y:y+h-1, x:x+w-1, :);
        end


        function grayImg = convertToGrayscale(obj, img)
            % convertToGrayscale 将RGB图像转换为灰度图
            %   grayImg = obj.convertToGrayscale(img)
            %
            % 输入：
            %   img - 输入图像（彩色或灰度）
            %
            % 输出：
            %   grayImg - 灰度图像（double 类型，便于后续数值计算）
            %
            % 说明：
            %   若输入已是灰度图，直接转换为double后返回。
            %   最终输出归一到 [0, 1] 范围的double矩阵。

            if isempty(img)
                grayImg = [];
                return;
            end

            if size(img, 3) == 3
                % RGB → 灰度（使用标准亮度权重）
                grayImg = rgb2gray(img);
            else
                % 已是单通道，直接使用
                grayImg = img;
            end

            % 统一转换为 double 并归一化到 [0, 1]
            if isinteger(grayImg)
                grayImg = im2double(grayImg);
            elseif isa(grayImg, 'single')
                grayImg = double(grayImg);
            elseif max(grayImg(:)) > 1
                grayImg = im2double(grayImg);
            end
        end


        function resizedImg = normalizeSize(obj, img, targetSize)
            % normalizeSize 将图像缩放到指定尺寸
            %   resizedImg = obj.normalizeSize(img)
            %   resizedImg = obj.normalizeSize(img, targetSize)
            %
            % 输入：
            %   img        - 输入图像
            %   targetSize - 可选，1×2 向量 [高度, 宽度]，默认使用obj.targetSize
            %
            % 输出：
            %   resizedImg - 缩放后的图像
            %
            % 说明：
            %   使用双三次插值（bicubic），抗锯齿，保持图像质量。

            if isempty(img)
                resizedImg = [];
                return;
            end

            if nargin < 3 || isempty(targetSize)
                targetSize = obj.targetSize;
            end

            % 双三次插值缩放，保留高频细节
            resizedImg = imresize(img, targetSize, 'bicubic', 'AntiAliasing', true);
        end


        function eqImg = equalizeHistogram(obj, img)
            % equalizeHistogram 对灰度图像进行直方图均衡化
            %   eqImg = obj.equalizeHistogram(img)
            %
            % 输入：
            %   img - 灰度图像（double 或 uint8）
            %
            % 输出：
            %   eqImg - 直方图均衡化后的图像（double类型，[0,1]范围）
            %
            % 说明：
            %   直方图均衡化增强对比度，改善光照不均的影响。
            %   输入若为彩色图像，先转为灰度再处理。

            if isempty(img)
                eqImg = [];
                return;
            end

            % 如果输入是彩色图，先灰度化
            if size(img, 3) == 3
                grayImg = obj.convertToGrayscale(img);
            else
                grayImg = img;
            end

            % 确保为double类型
            if ~isa(grayImg, 'double')
                grayImg = im2double(grayImg);
            end

            % histeq 要求输入范围 [0, 1]
            eqImg = histeq(grayImg);
        end


        function alignedImg = alignFace(obj, img)
            % alignFace 基于图像矩（Hu矩）进行旋转校正
            %   alignedImg = obj.alignFace(img)
            %
            % 输入：
            %   img - 人脸灰度图像
            %
            % 输出：
            %   alignedImg - 旋转校正后的人脸图像（尺寸与输入相同）
            %
            % 原理：
            %   计算图像的二阶中心矩（协方差矩阵），利用主轴方向（最大特征值
            %   对应的特征向量方向）估算人脸的倾斜角度，反方向旋转校正。
            %
            %   具体步骤：
            %   1. 将图像视为二维密度分布，计算质心 (centroid)
            %   2. 计算二阶中心矩 μ20, μ02, μ11
            %   3. 构造协方差矩阵并做特征值分解
            %   4. 主轴角度 = atan2(特征向量_y, 特征向量_x)
            %   5. 以质心为中心反向旋转图像

            if isempty(img)
                alignedImg = [];
                return;
            end

            % 确保为灰度图像且为double
            if size(img, 3) == 3
                workImg = obj.convertToGrayscale(img);
            else
                workImg = img;
            end
            if ~isa(workImg, 'double')
                workImg = im2double(workImg);
            end

            try
                % 获取图像尺寸
                [h, w] = size(workImg);

                % 生成网格坐标
                [X, Y] = meshgrid(1:w, 1:h);

                % 计算零阶矩（总质量/像素和）
                m00 = sum(workImg(:));

                % 若图像全黑或几乎全黑，不进行旋转
                if m00 < 1e-10
                    alignedImg = img;
                    return;
                end

                % 计算一阶矩，得到质心 (centroid)
                m10 = sum(sum(X .* workImg));
                m01 = sum(sum(Y .* workImg));
                cx = m10 / m00;
                cy = m01 / m00;

                % 计算二阶中心矩
                Xc = X - cx;
                Yc = Y - cy;
                mu20 = sum(sum(Xc.^2 .* workImg)) / m00;
                mu02 = sum(sum(Yc.^2 .* workImg)) / m00;
                mu11 = sum(sum(Xc .* Yc .* workImg)) / m00;

                % 构造协方差矩阵并计算主轴方向
                covMat = [mu20, mu11; mu11, mu02];

                % 特征值分解，特征向量即主轴方向
                [eigVec, ~] = eig(covMat);

                % 主轴角度（弧度），取第一个特征向量方向
                angleRad = atan2(eigVec(2, 1), eigVec(1, 1));

                % 将角度转换到度数，并将主轴对齐到垂直方向（旋转-90°使脸摆正）
                % 对于人脸，偏转角度通常较小，取与垂直方向的偏差
                angleDeg = rad2deg(angleRad) - 90;

                % 如果角度过小（<1°），跳过旋转以避免不必要的插值损失
                if abs(angleDeg) < 1
                    alignedImg = workImg;
                    return;
                end

                % 以质心为中心进行旋转校正
                tform = affine2d([cosd(-angleDeg), -sind(-angleDeg), 0; ...
                                  sind(-angleDeg),  cosd(-angleDeg), 0; ...
                                  0, 0, 1]);

                % 应用仿射变换，输出尺寸与输入一致
                alignedImg = imwarp(workImg, tform, ...
                    'OutputView', imref2d(size(workImg)), ...
                    'Interp', 'bicubic', 'FillValues', 0);

            catch ME
                % 旋转校正失败时返回原图，不阻塞流水线
                warning('FacePreprocessor:alignFailed', ...
                    '人脸对齐失败: %s，返回原图', ME.message);
                alignedImg = img;
            end
        end


        function [processedImg, stepRecords] = preprocessSingle(obj, img)
            % preprocessSingle 单张图像的完整预处理流水线
            %   [processedImg, stepRecords] = obj.preprocessSingle(img)
            %
            % 输入：
            %   img - 原始输入图像（RGB或灰度）
            %
            % 输出：
            %   processedImg - 经过完整流水线处理后的最终图像
            %                  尺寸为 obj.targetSize，灰度，double类型
            %   stepRecords  - N×2 cell 数组，每行记录一个处理步骤：
            %                  {步骤名称, 该步骤输出的图像}
            %                  用于界面分步演示
            %
            % 流水线步骤：
            %   1. 人脸检测（Viola-Jones）  →  若失败，回退为缩放全图
            %   2. 裁剪人脸区域
            %   3. 灰度化
            %   4. 尺寸归一化到 targetSize
            %   5. 直方图均衡化
            %   6. 基于图像矩的旋转对齐
            %
            % 说明：
            %   当人脸检测失败时（无人脸被检出），流水线不会中断，而是直接
            %   将原图缩放到目标尺寸继续处理，并进行通知。

            % 输入校验
            if isempty(img)
                error('FacePreprocessor:emptyInput', '输入图像不能为空');
            end

            % 初始化步骤记录
            stepRecords = cell(0, 2);

            % ========== 步骤1：人脸检测 ==========
            bbox = obj.detectFace(img);
            hasFace = ~isempty(bbox);

            if hasFace
                stepRecords(end+1, :) = {'1. 人脸检测', img};
            else
                % 检测失败时，将原图加入记录并标记
                stepRecords(end+1, :) = {'1. 人脸检测（未检测到人脸，回退为全图处理）', img};
                warning('FacePreprocessor:noFaceDetected', ...
                    '未检测到人脸，将对全图进行处理');
            end

            % ========== 步骤2：裁剪人脸 ==========
            if hasFace
                currentImg = obj.cropFace(img, bbox);
                stepRecords(end+1, :) = {'2. 人脸裁剪', currentImg};
            else
                % 无人脸时保留原图
                currentImg = img;
                stepRecords(end+1, :) = {'2. 人脸裁剪（跳过）', currentImg};
            end

            % ========== 步骤3：灰度化 ==========
            currentImg = obj.convertToGrayscale(currentImg);
            stepRecords(end+1, :) = {'3. 灰度化', currentImg};

            % ========== 步骤4：尺寸归一化 ==========
            currentImg = obj.normalizeSize(currentImg);
            stepRecords(end+1, :) = {'4. 尺寸归一化', currentImg};

            % ========== 步骤5：直方图均衡化 ==========
            currentImg = obj.equalizeHistogram(currentImg);
            stepRecords(end+1, :) = {'5. 直方图均衡化', currentImg};

            % ========== 步骤6：旋转对齐 ==========
            currentImg = obj.alignFace(currentImg);
            stepRecords(end+1, :) = {'6. 对齐校正', currentImg};

            % 返回最终处理结果
            processedImg = currentImg;
        end


        function results = preprocessBatch(obj, imagePaths, progressCallback)
            % preprocessBatch 批量预处理图像
            %   results = obj.preprocessBatch(imagePaths)
            %   results = obj.preprocessBatch(imagePaths, progressCallback)
            %
            % 输入：
            %   imagePaths       - 图像文件路径的 cell 数组（每元素为字符串路径）
            %   progressCallback - 可选，函数句柄 @(current, total, currentPath)，
            %                      每处理完一张图片后调用，用于更新进度显示
            %
            % 输出：
            %   results - struct 数组，长度等于 imagePaths 长度，每个元素包含：
            %       .imagePath    - 原始文件路径
            %       .processedImg - 预处理后的图像（double矩阵）
            %       .success      - 是否成功处理 (logical)
            %       .errorMsg     - 若失败，错误信息（字符串）；成功则为 ''
            %
            % 说明：
            %   遍历所有图像路径，逐张调用 preprocessSingle 进行处理。
            %   单张失败不会中断整体流程，错误信息记录在对应 results 中。
            %   若提供了 progressCallback，每处理一张后调用它以更新进度。

            % 输入校验
            if isempty(imagePaths)
                results = struct('imagePath', {}, 'processedImg', {}, ...
                                 'success', {}, 'errorMsg', {});
                return;
            end

            % 确保 imagePaths 为 cell 数组
            if ischar(imagePaths)
                imagePaths = {imagePaths};
            elseif isstring(imagePaths)
                imagePaths = cellstr(imagePaths);
            end

            numImages = length(imagePaths);

            % 预分配结果结构体数组
            results = repmat(struct('imagePath', '', 'processedImg', [], ...
                                    'success', false, 'errorMsg', ''), ...
                             numImages, 1);

            % 逐张处理
            for i = 1:numImages
                currentPath = imagePaths{i};

                % 记录路径
                results(i).imagePath = currentPath;

                try
                    % 读取图像
                    img = imread(currentPath);

                    % 执行单张预处理流水线
                    [processedImg, ~] = obj.preprocessSingle(img);

                    % 记录结果
                    results(i).processedImg = processedImg;
                    results(i).success = true;
                    results(i).errorMsg = '';

                catch ME
                    % 单张失败不阻塞整体流程
                    results(i).processedImg = [];
                    results(i).success = false;
                    results(i).errorMsg = ME.message;
                    warning('FacePreprocessor:batchItemFailed', ...
                        '处理失败 [%d/%d] %s: %s', ...
                        i, numImages, currentPath, ME.message);
                end

                % 调用进度回调（若提供）
                if nargin >= 3 && ~isempty(progressCallback) && isa(progressCallback, 'function_handle')
                    try
                        progressCallback(i, numImages, currentPath);
                    catch
                        % 回调函数自身异常不阻塞处理流程
                    end
                end
            end
        end
    end

    % ==================== 静态工具方法 ====================
    methods (Static)
        function demo()
            % demo 演示 FacePreprocessor 的完整使用流程
            %
            % 用法：
            %   FacePreprocessor.demo()
            %
            % 说明：
            %   选择一个图像文件，展示完整的预处理流水线结果，
            %   包括分步中间结果的可视化。

            % 选择图像文件
            [filename, pathname] = uigetfile( ...
                {'*.jpg;*.png;*.bmp;*.jpeg', '图像文件 (*.jpg,*.png,*.bmp)'; ...
                 '*.*', '所有文件 (*.*)'}, ...
                '选择一张包含人脸的图像');

            if isequal(filename, 0)
                disp('未选择图像，演示取消。');
                return;
            end

            filePath = fullfile(pathname, filename);

            try
                % 读取图像
                originalImg = imread(filePath);
                fprintf('已加载图像: %s  [%d×%d×%d]\n', ...
                    filePath, size(originalImg,1), size(originalImg,2), size(originalImg,3));

                % 创建预处理器
                preprocessor = FacePreprocessor([64, 64]);

                % 执行完整流水线
                tic;
                [processedImg, stepRecords] = preprocessor.preprocessSingle(originalImg);
                elapsed = toc;

                fprintf('预处理完成，耗时: %.3f 秒\n', elapsed);

                % 可视化分步结果
                numSteps = size(stepRecords, 1);
                figure('Name', '人脸预处理流水线 - 分步演示', ...
                       'NumberTitle', 'off', ...
                       'Position', [100, 100, 1200, 800]);

                % 第一行：原始图和最终结果
                subplot(2, numSteps, 1);
                imshow(originalImg);
                title('原始图像', 'FontSize', 12, 'FontWeight', 'bold');

                subplot(2, numSteps, numSteps + 1);
                imshow(processedImg);
                title('最终预处理结果', 'FontSize', 12, 'FontWeight', 'bold');

                % 第二行：各中间步骤
                for s = 1:numSteps
                    subplot(2, numSteps, s + 1);  % 第一行从第2列开始
                    stepImg = stepRecords{s, 2};
                    if size(stepImg, 3) == 1
                        imshow(stepImg, []);
                    else
                        imshow(stepImg);
                    end
                    title(stepRecords{s, 1}, 'FontSize', 10, 'FontWeight', 'normal');
                end

                sgtitle(sprintf('人脸预处理流水线演示  |  原始尺寸: %d×%d  →  目标尺寸: %d×%d', ...
                    size(originalImg,2), size(originalImg,1), ...
                    preprocessor.targetSize(2), preprocessor.targetSize(1)), ...
                    'FontSize', 14, 'FontWeight', 'bold');

                fprintf('演示完成，共展示 %d 个处理步骤。\n', numSteps);

            catch ME
                fprintf('演示失败: %s\n', ME.message);
                rethrow(ME);
            end
        end
    end
end
