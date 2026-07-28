classdef RealtimeCapture < handle
% REALTIMECAPTURE 实时摄像头采集与识别类
%
% 封装摄像头管理、视频预览和拍照识别功能。
% C-05决策：每隔N帧检测一次人脸（默认N=5），中间帧沿用检测框
%
% 用法:
%   cam = RealtimeCapture();
%   cam.open(axesHandle);
%   cam.close();
%   result = cam.capture(pcaModel, svmModel, ldaModel, useLDA);
%
% 线性代数知识点：实时识别是对每帧执行与离线相同的矩阵运算流水线

    properties
        hCam            % webcam 对象
        hTimer          % timer 对象（视频预览）
        hAxes           % 显示预览的 UIAxes
        hImage          % imshow 图像对象
        detector        % 人脸检测器
        lastBbox        % 最近一次检测到的人脸框
        frameCount      % 帧计数器
        skipN           % 跳帧数
        isRunning       % 是否正在运行
    end

    methods
        function obj = RealtimeCapture()
            obj.detector = vision.CascadeObjectDetector('FrontalFaceCART', ...
                'MergeThreshold', 5, 'MinSize', [30, 30]);
            obj.lastBbox = [];
            obj.frameCount = 0;
            obj.skipN = 5;
            obj.isRunning = false;
        end

        function open(obj, axesHandle)
        % OPEN 打开摄像头并开始实时预览
            obj.hAxes = axesHandle;
            try
                obj.hCam = webcam();
            catch ME
                error('无法打开摄像头: %s', ME.message);
            end
            obj.frameCount = 0;
            obj.lastBbox = [];
            firstFrame = snapshot(obj.hCam);
            obj.hImage = imshow(firstFrame, 'Parent', obj.hAxes);
            obj.hAxes.Visible = 'off';
            obj.hTimer = timer(...
                'TimerFcn', @(~,~) obj.previewCallback(), ...
                'Period', 1/30, 'ExecutionMode', 'fixedRate', ...
                'BusyMode', 'drop', 'ErrorFcn', @(~,~) []);
            start(obj.hTimer);
            obj.isRunning = true;
        end

        function close(obj)
        % CLOSE 关闭摄像头，释放硬件资源
            if ~isempty(obj.hTimer) && isvalid(obj.hTimer)
                stop(obj.hTimer);
                delete(obj.hTimer);
                obj.hTimer = [];
            end
            if ~isempty(obj.hCam)
                try delete(obj.hCam); catch, end
                obj.hCam = [];
            end
            obj.lastBbox = [];
            obj.frameCount = 0;
            obj.isRunning = false;
        end

        function result = capture(obj, pcaModel, svmModel, ldaModel, useLDA)
        % CAPTURE 拍照并执行完整识别流水线
            if isempty(obj.hCam), error('摄像头未打开'); end
            frame = snapshot(obj.hCam);
            result = recognizePipeline(frame, pcaModel, svmModel, ...
                ldaModel, useLDA, struct('targetSize', [128,128]), obj.detector);
            result.capturedFrame = frame;
        end

        function setSkipN(obj, n)
            obj.skipN = max(1, round(n));
        end

        function delete(obj)
            close(obj);
        end
    end

    methods (Access = private)
        function previewCallback(obj)
        % PREVIEWCALLBACK 定时器回调：更新视频预览帧
            try
                if isempty(obj.hCam), return; end
                frame = snapshot(obj.hCam);
                obj.frameCount = obj.frameCount + 1;
                if mod(obj.frameCount, obj.skipN) == 1 || isempty(obj.lastBbox)
                    grayFrame = rgb2gray(frame);
                    bbox = step(obj.detector, grayFrame);
                    if ~isempty(bbox)
                        areas = bbox(:,3) .* bbox(:,4);
                        [~, maxIdx] = max(areas);
                        obj.lastBbox = bbox(maxIdx, :);
                    else
                        obj.lastBbox = [];
                    end
                end
                if ~isempty(obj.lastBbox)
                    frame = insertShape(frame, 'Rectangle', obj.lastBbox, ...
                        'Color', 'green', 'LineWidth', 3);
                end
                if ~isempty(obj.hImage) && isvalid(obj.hImage)
                    set(obj.hImage, 'CData', frame);
                else
                    obj.hImage = imshow(frame, 'Parent', obj.hAxes);
                    obj.hAxes.Visible = 'off';
                end
            catch
            end
        end
    end
end
