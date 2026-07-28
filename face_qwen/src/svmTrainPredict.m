function model = svmTrainPredict(features, labels, config)
% SVMTRAINPREDICT SVM多分类训练与预测
%
% 使用 MATLAB fitcecoc() 实现多分类SVM（一对一策略）
%
% 输入:
%   features - 训练特征矩阵 (N×k)，每行为一个样本的PCA/LDA特征
%   labels   - 训练标签 (N×1 cell)，每行为人员名称
%   config   - (可选) 配置结构体:
%     .kernelFunction - 核函数类型: 'linear'(默认), 'rbf', 'poly', 'sigmoid'
%     .boxConstraint  - 惩罚系数C: 默认1.0，范围[0.01, 100]
%
% 输出:
%   model - SVM模型结构体:
%     .classifier    - fitcecoc 训练好的分类器对象
%     .trainTime     - 训练耗时（秒）
%     .config        - 使用的配置参数
%     .classNames    - 类别名称列表
%     .numClasses    - 类别数
%
% 线性代数知识点：
%   SVM决策边界: w^T * x + b = 0（超平面方程）
%   核函数将数据映射到高维空间，使线性不可分的数据变得可分
%   一对一策略：C个类别需要 C*(C-1)/2 个二分类器（33类→528个）

    if nargin < 3 || isempty(config)
        config = struct();
    end
    if ~isfield(config, 'kernelFunction')
        config.kernelFunction = 'linear';
    end
    if ~isfield(config, 'boxConstraint')
        config.boxConstraint = 1.0;
    end

    % 确保标签为 categorical 类型
    if iscell(labels)
        labels = categorical(labels);
    end

    classNames = categories(labels);
    numClasses = length(classNames);

    % ---- 训练多分类SVM ----
    % fitcecoc: Error-Correcting Output Codes 多分类框架
    % templateSVM: 定义二分类SVM学习器模板
    %
    % 关键参数：
    %   KernelFunction - 核函数（linear/rbf/poly/sigmoid）
    %   BoxConstraint  - 正则化参数C（越大越严格）
    %   Standardize    - 特征标准化（提升收敛稳定性）
    %   FitPosterior   - 拟合后验概率（输出置信度）
    %   Coding         - 一对一策略，33类→528个二分类器
    tStart = tic;

    svmTemplate = templateSVM(...
        'KernelFunction', config.kernelFunction, ...
        'BoxConstraint', config.boxConstraint, ...
        'Standardize', true);

    model.classifier = fitcecoc(features, labels, ...
        'Learners', svmTemplate, ...
        'Coding', 'onevsone');  % 一对一多分类策略

    model.trainTime = toc(tStart);
    model.config = config;
    model.classNames = classNames;
    model.numClasses = numClasses;
end
