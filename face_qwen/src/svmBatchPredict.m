function results = svmBatchPredict(svmModel, features, trueLabels)
% SVMBATCHPREDICT 批量测试集预测
%
% 输入:
%   svmModel   - 训练好的SVM模型
%   features   - 测试特征矩阵 (M×k)
%   trueLabels - 真实标签 (M×1 cell)
%
% 输出:
%   results - 结构体:
%     .predictions  - 预测标签 (M×1 cell)
%     .confidences  - 置信度 (M×1)
%     .accuracy     - 整体识别精度 (0~1)
%     .correct      - 正确标记 (M×1 logical)
%     .confusionMatrix - 混淆矩阵 (C×C)
%     .perClassAccuracy - 每类精度 (C×1)
%     .testTime     - 批量测试耗时（秒）

    M = size(features, 1);
    if iscell(trueLabels)
        trueLabels = categorical(trueLabels);
    end

    predictions = cell(M, 1);
    confidences = zeros(M, 1);

    tStart = tic;
    for i = 1:M
        feat = features(i, :);
        label = predict(svmModel.classifier, feat);
        predictions{i} = char(label);
        confidences(i) = NaN;
    end
    results.testTime = toc(tStart);

    predCat = categorical(predictions);
    results.predictions = predictions;
    results.confidences = confidences;
    results.correct = (predCat == trueLabels);
    results.accuracy = sum(results.correct) / M;

    % 混淆矩阵
    results.confusionMatrix = confusionmat(trueLabels, predCat);

    % 每类精度
    classNames = svmModel.classNames;
    C = length(classNames);
    perClassAcc = zeros(C, 1);
    for c = 1:C
        mask = trueLabels == classNames{c};
        if sum(mask) > 0
            perClassAcc(c) = sum(results.correct(mask)) / sum(mask);
        end
    end
    results.perClassAccuracy = perClassAcc;
end
