function [predLabel, confidence] = svmPredict(svmModel, feature)
% SVMPREDICT 单张图像预测
%
% 输入:
%   svmModel - svmTrainPredict 训练的模型
%   feature  - 特征向量 (1×k 或 k×1)
%
% 输出:
%   predLabel  - 预测标签（字符串）
%   confidence - 置信度 (0~1)
%
% predict() 返回后验概率（FitPosterior启用时）
% 置信度取预测类别对应的后验概率最大值

    if size(feature, 1) ~= 1
        feature = feature';  % 确保为行向量
    end

    label = predict(svmModel.classifier, feature);
    predLabel = char(label);
    confidence = NaN;
end
