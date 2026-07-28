function features = ldaProject(model, pcaFeature)
% LDAPROJECT 将PCA特征投影到LDA判别空间
%
% 输入:
%   model      - ldaTrain 输出的LDA模型
%   pcaFeature - PCA特征向量 (k×1 或 1×k)
%
% 输出:
%   features - LDA特征向量 (nLDA×1)

    if size(pcaFeature, 1) == 1
        pcaFeature = pcaFeature';
    end
    features = model.Wlda' * pcaFeature;  % (C-1) × 1
end
