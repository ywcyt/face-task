function result = recognizePipeline(imageInput, pcaModel, svmModel, ...
    ldaModel, useLDA, preprocessConfig, detector)
% RECOGNIZEPIPELINE 完整识别流水线封装
%
% 封装端到端识别流程：图像输入 → 预处理 → PCA投影 → (可选LDA) → SVM预测
%
% 输入:
%   imageInput     - 图像文件路径 或 图像矩阵 (h×w×3)
%   pcaModel       - PCA模型（pcaTrain输出）
%   svmModel       - SVM模型（svmTrainPredict输出）
%   ldaModel       - (可选) LDA模型（ldaTrain输出），不用LDA时传[]
%   useLDA         - (可选) 是否使用LDA，默认false
%   preprocessConfig - (可选) 预处理配置，默认目标尺寸[128,128]
%   detector       - (可选) 人脸检测器对象，复用避免重复创建
%
% 输出:
%   result - 识别结果结构体:
%     .predLabel   - 预测标签（人员名称）
%     .confidence  - 置信度 (0~1)
%     .time        - 识别总耗时（秒）
%     .timeDetail  - 各步骤耗时:
%       .preprocess - 预处理耗时
%       .project    - 特征投影耗时
%       .predict    - SVM预测耗时
%     .preprocessSteps - 预处理各步骤结果（用于分步演示）
%     .pcaFeature  - PCA特征向量
%     .ldaFeature  - LDA特征向量（使用LDA时）
%     .processedImage - 预处理后的图像

    if nargin < 5 || isempty(useLDA)
        useLDA = false;
    end
    if nargin < 6 || isempty(preprocessConfig)
        preprocessConfig = struct('targetSize', [128, 128]);
    end
    if nargin < 7
        detector = [];
    end

    result = struct();
    tTotal = tic;

    % ---- 步骤1: 人脸预处理 ----
    tStep = tic;
    [processedImg, steps] = facePreprocess(imageInput, ...
        preprocessConfig.targetSize, detector);
    result.timeDetail.preprocess = toc(tStep);
    result.preprocessSteps = steps;
    result.processedImage = processedImg;

    % ---- 步骤2: PCA特征投影 ----
    % 公式: y = W^T * (x - ψ)
    tStep = tic;
    pcaFeature = pcaProject(pcaModel, processedImg);
    result.pcaFeature = pcaFeature;
    result.timeDetail.project = toc(tStep);

    % ---- 步骤3: (可选) LDA投影 ----
    if useLDA && ~isempty(ldaModel)
        tStep = tic;
        ldaFeature = ldaProject(ldaModel, pcaFeature);
        result.ldaFeature = ldaFeature;
        featureForSVM = ldaFeature';  % 转为行向量
        result.timeDetail.project = result.timeDetail.project + toc(tStep);
    else
        featureForSVM = pcaFeature';  % 转为行向量
    end

    % ---- 步骤4: SVM预测 ----
    tStep = tic;
    [predLabel, confidence] = svmPredict(svmModel, featureForSVM);
    result.predLabel = predLabel;
    result.confidence = confidence;
    result.timeDetail.predict = toc(tStep);

    result.time = toc(tTotal);
end
