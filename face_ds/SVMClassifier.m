classdef SVMClassifier < handle
    % SVMClassifier 多类SVM分类器，基于fitcecoc（一对多纠错输出编码）
    % 使用一对一策略：33类 → 528个二分类器
    % 兼容 MATLAB R2020a
    %
    % 属性:
    %   model         - 训练好的ECOC模型 (CompactClassificationECOC)
    %   kernelType    - 核函数类型 ('linear', 'gaussian', 'polynomial' 等)
    %   boxConstraint - 盒子约束参数 (C)
    %   isTrained     - 模型是否已训练
    %   trainingTime  - 训练耗时（秒）
    %   numClasses    - 类别总数（固定为33）

    properties
        model           % 训练好的ECOC模型
        kernelType char = 'gaussian'   % 核函数类型，默认高斯核
        boxConstraint double = 1       % 盒子约束参数C，默认1
        isTrained logical = false      % 训练标志
        trainingTime double = 0        % 训练耗时（秒）
        numClasses double = 33         % 类别总数
    end

    methods
        function obj = SVMClassifier()
            % SVMClassifier 构造函数
            % 初始化一个空的SVM多类分类器
            % 使用 handle 类，支持传引用操作
            obj.model = [];
            obj.isTrained = false;
        end

        function train(obj, features, labels, kernelType, boxConstraint)
            % TRAIN 训练ECOC SVM多类分类器
            %   输入:
            %       features      - 训练特征矩阵 [N x D]，N为样本数，D为特征维度
            %       labels        - 训练标签向量 [N x 1]，取值范围 1~numClasses
            %       kernelType    - (可选) 核函数类型，如 'linear', 'gaussian', 'polynomial'
            %       boxConstraint - (可选) 盒子约束参数C，正值
            %   输出: 无，训练结果保存在 obj.model 中
            %
            %   策略: 一对一 (one-vs-one)，33类共产生 33*(33-1)/2 = 528 个二分类器
            %   每个二分类器使用 templateSVM，Standardize=true, FitPosterior=true

            % 处理可选参数
            if nargin >= 4 && ~isempty(kernelType)
                obj.kernelType = kernelType;
            end
            if nargin >= 5 && ~isempty(boxConstraint)
                obj.boxConstraint = boxConstraint;
            end

            % 验证输入
            if isempty(features) || isempty(labels)
                error('特征矩阵和标签向量不能为空');
            end
            if size(features, 1) ~= length(labels)
                error('样本数必须与标签数匹配');
            end

            % 确保标签为整数列向量（1-based，与fitcecoc要求一致）
            labels = double(labels(:));
            obj.numClasses = length(unique(labels));
            fprintf('训练开始: 样本数=%d, 特征维度=%d, 类别数=%d, 核函数=%s, C=%.4f\n', ...
                size(features, 1), size(features, 2), obj.numClasses, obj.kernelType, obj.boxConstraint);

            % 构造 SVM 模板
            % Standardize=true : 自动对每个特征进行标准化（z-score）
            svmTemplate = templateSVM(...
                'KernelFunction', obj.kernelType, ...
                'BoxConstraint', obj.boxConstraint, ...
                'Standardize', true);

            % 训练 ECOC 模型
            % Coding='onevsone' : 一对一编码设计，每对类别训练一个二分类器
            % 33类时编码矩阵大小为 33 x 528，每列对应一对类别的区分
            tic;
            try
                % 尝试带 FitPosterior 的训练（部分 MATLAB 版本支持）
                % FitPosterior=true : 使二分类器能够输出后验概率
                obj.model = fitcecoc(...
                    features, labels, ...
                    'Learners', svmTemplate, ...
                    'Coding', 'onevsone', ...
                    'FitPosterior', true, ...
                    'Verbose', 0);
                obj.trainingTime = toc;
                obj.isTrained = true;
                fprintf('训练完成，耗时: %.2f 秒 (带后验概率)\n', obj.trainingTime);
            catch
                % 降级：不带 FitPosterior 重新训练
                fprintf('FitPosterior 不受支持，降级为不带后验概率模式...\n');
                tic;
                obj.model = fitcecoc(...
                    features, labels, ...
                    'Learners', svmTemplate, ...
                    'Coding', 'onevsone', ...
                    'Verbose', 0);
                obj.trainingTime = toc;
                obj.isTrained = true;
                fprintf('训练完成，耗时: %.2f 秒 (无后验概率)\n', obj.trainingTime);
            end
        end

        function [labels, confidence, scores] = predict(obj, features)
            % PREDICT 使用训练好的模型进行预测
            %   输入:
            %       features - 测试特征矩阵 [N x D]
            %   输出:
            %       labels      - 预测类别标签 [N x 1]
            %       confidence  - 预测置信度 [N x 1]，取值范围 [0,1]
            %       scores      - 各类别的分数 [N x numClasses]

            if ~obj.isTrained || isempty(obj.model)
                error('模型尚未训练，请先调用 train 方法');
            end

            % 获取预测结果和分数
            [labels, scores] = predict(obj.model, features);
            labels = double(labels);

            % 尝试获取后验概率作为置信度
            try
                % 当 FitPosterior=true 时，scores 为后验概率
                % 检查 scores 是否在 [0,1] 范围内
                if all(scores(:) >= 0 & scores(:) <= 1)
                    % scores 已经是后验概率
                    idx = sub2ind(size(scores), (1:size(scores, 1))', labels);
                    confidence = scores(idx);
                else
                    % scores 为决策值，需要转换为置信度
                    % 使用 softmax 归一化
                    confidence = 1 ./ (1 + exp(-max(scores, [], 2)));
                end
            catch
                % 降级：使用最大决策分数经 sigmoid 转换
                confidence = 1 ./ (1 + exp(-max(scores, [], 2)));
            end
        end

        function [accuracy, confusionMatrix, perClassAccuracy] = evaluate(obj, testFeatures, testLabels)
            % EVALUATE 评估模型在测试集上的表现
            %   输入:
            %       testFeatures - 测试特征矩阵 [N x D]
            %       testLabels   - 测试真实标签 [N x 1]
            %   输出:
            %       accuracy          - 整体准确率 (标量, 0~1)
            %       confusionMatrix   - 混淆矩阵 [numClasses x numClasses]
            %                           行: 真实类别, 列: 预测类别
            %       perClassAccuracy  - 每类准确率 [numClasses x 1]

            if ~obj.isTrained || isempty(obj.model)
                error('模型尚未训练，请先调用 train 方法');
            end

            % 确保测试标签为列向量
            testLabels = double(testLabels(:));

            % 预测
            predLabels = obj.predict(testFeatures);

            % 计算混淆矩阵
            confusionMatrix = confusionmat(testLabels, predLabels);

            % 计算整体准确率
            correctCount = sum(predLabels == testLabels);
            totalCount = length(testLabels);
            accuracy = correctCount / totalCount;

            % 计算每类准确率
            perClassAccuracy = zeros(obj.numClasses, 1);
            for c = 1:obj.numClasses
                idxThisClass = (testLabels == c);
                if sum(idxThisClass) > 0
                    perClassAccuracy(c) = sum(predLabels(idxThisClass) == c) / sum(idxThisClass);
                else
                    perClassAccuracy(c) = NaN; % 测试集中没有该类样本
                end
            end

            % 打印评估结果摘要
            fprintf('===== 模型评估结果 =====\n');
            fprintf('整体准确率: %.2f%%\n', accuracy * 100);
            fprintf('测试样本总数: %d\n', totalCount);
            fprintf('正确分类数: %d\n', correctCount);
            fprintf('各类准确率范围: %.2f%% ~ %.2f%%\n', ...
                min(perClassAccuracy(~isnan(perClassAccuracy))) * 100, ...
                max(perClassAccuracy(~isnan(perClassAccuracy))) * 100);
            fprintf('========================\n');
        end

        function saveModel(obj, filePath)
            % SAVEMODEL 将训练好的模型保存到磁盘
            %   输入:
            %       filePath - 保存路径（含文件名），建议以 .mat 结尾
            %
            %   保存内容: model, kernelType, boxConstraint, isTrained,
            %             trainingTime, numClasses 等全部属性

            if ~obj.isTrained || isempty(obj.model)
                error('模型尚未训练，无可保存的内容');
            end

            % 提取需要保存的变量
            modelStruct = struct();
            modelStruct.model = obj.model;
            modelStruct.kernelType = obj.kernelType;
            modelStruct.boxConstraint = obj.boxConstraint;
            modelStruct.isTrained = obj.isTrained;
            modelStruct.trainingTime = obj.trainingTime;
            modelStruct.numClasses = obj.numClasses;

            % 保存到文件
            save(filePath, '-struct', 'modelStruct');
            fprintf('模型已保存至: %s\n', filePath);
        end

        function loadModel(obj, filePath)
            % LOADMODEL 从磁盘加载训练好的模型
            %   输入:
            %       filePath - 模型文件路径（.mat 文件）
            %
            %   加载后自动恢复所有属性

            if ~exist(filePath, 'file')
                error('模型文件不存在: %s', filePath);
            end

            % 加载文件内容
            loaded = load(filePath);

            % 检查必要字段
            requiredFields = {'model', 'kernelType', 'boxConstraint', ...
                              'isTrained', 'trainingTime', 'numClasses'};
            for i = 1:length(requiredFields)
                if ~isfield(loaded, requiredFields{i})
                    error('模型文件缺少必要字段: %s', requiredFields{i});
                end
            end

            % 恢复属性
            obj.model = loaded.model;
            obj.kernelType = loaded.kernelType;
            obj.boxConstraint = loaded.boxConstraint;
            obj.isTrained = loaded.isTrained;
            obj.trainingTime = loaded.trainingTime;
            obj.numClasses = loaded.numClasses;

            fprintf('模型已从 %s 加载\n', filePath);
            fprintf('  核函数: %s, 盒子约束: %.4f\n', obj.kernelType, obj.boxConstraint);
            fprintf('  类别数: %d, 训练耗时: %.2f 秒\n', obj.numClasses, obj.trainingTime);
        end

        function info = getModelInfo(obj)
            % GETMODELINFO 获取当前模型的信息摘要
            %   输出:
            %       info - 结构体，包含模型的关键信息字段
            %
            %   该函数返回信息而不打印（调用方可根据需要自行显示）

            info = struct();

            if obj.isTrained && ~isempty(obj.model)
                % 模型已训练，返回详细信息
                info.isTrained = true;
                info.numClasses = obj.numClasses;
                info.kernelType = obj.kernelType;
                info.boxConstraint = obj.boxConstraint;
                info.trainingTime = obj.trainingTime;

                % 从ECOC模型中提取二分类器数量
                % CompactClassificationECOC 的 BinaryLearners 属性存有所有二分类器
                info.numBinaryLearners = numel(obj.model.BinaryLearners);
                info.expectedBinaryLearners = obj.numClasses * (obj.numClasses - 1) / 2;

                % 提取二分类器信息（仅第一个作参考）
                if info.numBinaryLearners > 0
                    firstLearner = obj.model.BinaryLearners{1};
                    info.svmType = class(firstLearner);
                    info.supportVectorsPerLearner = size(firstLearner.SupportVectors, 1);
                else
                    info.svmType = 'unknown';
                    info.supportVectorsPerLearner = 0;
                end

                % 获取类别顺序
                info.classNames = obj.model.ClassNames(:)';
            else
                % 模型未训练
                info.isTrained = false;
                info.numClasses = obj.numClasses;
                info.kernelType = obj.kernelType;
                info.boxConstraint = obj.boxConstraint;
                info.trainingTime = 0;
                info.numBinaryLearners = 0;
                info.expectedBinaryLearners = obj.numClasses * (obj.numClasses - 1) / 2;
                info.svmType = 'N/A';
                info.supportVectorsPerLearner = 0;
                info.classNames = [];
            end
        end
    end
end
