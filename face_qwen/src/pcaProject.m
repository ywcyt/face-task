function features = pcaProject(model, processedImage)
% PCAPROJECT 将单张图像投影到PCA特征空间
%
% 输入:
%   model        - pcaTrain 输出的PCA模型
%   processedImage - 预处理后的灰度图像矩阵 (h×w)
%
% 输出:
%   features - 特征向量 (k×1)
%
% 公式: y = W^T * (x - ψ)
%   x: 输入图像向量, ψ: 平均脸, W: 投影矩阵

    x = double(processedImage(:));          % d×1
    centered = x - model.meanFace;          % 中心化
    features = model.W' * centered;         % k×1
end
