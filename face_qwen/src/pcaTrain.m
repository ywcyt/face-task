function model = pcaTrain(processedImages, config)
% PCATRAIN 基于SVD的PCA特征提取（Eigenfaces方法）
%
% 核心思想：通过奇异值分解(SVD)找到数据的主要变化方向（主成分），
%   将高维人脸图像投影到低维特征空间，实现降维。
%
% 输入:
%   processedImages - cell数组，每个元素为预处理后的灰度图像矩阵 (h×w)
%   config          - 配置结构体:
%     .mode    - 'numComponents' 或 'varianceRatio'
%     .k       - 保留主成分数（mode='numComponents'时使用）
%     .varThreshold - 方差贡献率阈值（mode='varianceRatio'时使用，如0.95）
%
% 输出:
%   model - PCA模型结构体:
%     .meanFace    - 平均脸向量 (d×1)
%     .W           - 投影矩阵 (d×k)，每列为一个特征脸
%     .eigenvalues - 特征值向量 (k×1)
%     .varRatio    - 各主成分方差贡献率
%     .cumVarRatio - 累计方差贡献率
%     .k           - 实际保留的主成分数
%     .imgSize     - 图像尺寸 [h, w]
%     .trainFeatures - 训练集在特征空间的投影 (k×N)
%     .trainLabels   - 训练标签
%
% 线性代数知识点：
%   1. 协方差矩阵 C = A*A^T (d×d)，当d>>N时直接计算代价高
%   2. SVD技巧：对 A^T (N×d) 做SVD，避免显式构造d×d的协方差矩阵
%   3. A = [x1-ψ, ..., xN-ψ] 为居中后的数据矩阵
%   4. SVD: A^T = V*S*U^T → A = U*S*V^T
%   5. 特征值 λi = si^2/(N-1)，特征向量 = A*vi 归一化

    if nargin < 2
        config = struct('mode', 'numComponents', 'k', 50);
    end

    N = length(processedImages);
    imgSize = size(processedImages{1});
    d = imgSize(1) * imgSize(2);  % 像素维度，128×128=16384

    % ---- 步骤1: 构建数据矩阵 ----
    % 每张图像拉成一维列向量，构成矩阵 X ∈ R^(d×N)
    % 线性代数核心操作：图像矩阵→向量化
    X = zeros(d, N, 'double');
    for i = 1:N
        X(:, i) = double(processedImages{i}(:));
    end

    % ---- 步骤2: 中心化 ----
    % 计算平均脸: ψ = (1/N) * Σ(xi)
    % 平均脸是所有训练图像的像素级平均
    meanFace = mean(X, 2);  % d×1 向量

    % 中心化矩阵: A = [x1-ψ, x2-ψ, ..., xN-ψ] ∈ R^(d×N)
    A = X - meanFace;

    % ---- 步骤3: SVD分解 ----
    % 当 d >> N 时（16384 >> 264），使用SVD技巧：
    % 对 A^T ∈ R^(N×d) 做经济SVD：A^T = V * S * U^T
    % 其中 V ∈ R^(N×N), S ∈ R^(N×N), U ∈ R^(d×N)
    % 这等价于对 N×N 小矩阵 A^T*A 做特征值分解
    %
    % C-06决策：使用 svd() 而非 eig()，数值稳定性更优
    [V, S, ~] = svd(A', 'econ');

    % ---- 步骤4: 计算特征值和特征向量 ----
    % 从SVD得到特征值：λi = si^2 / (N-1)
    % 其中 si 是S矩阵的对角元素（奇异值）
    singularValues = diag(S);
    eigenvaluesAll = (singularValues .^ 2) / (N - 1);

    % 恢复原始空间的特征向量：ui = A * vi / ||A * vi||
    % A ∈ R^(d×N), V ∈ R^(N×N) → A*V ∈ R^(d×N)
    eigenvecsAll = A * V;  % d×N

    % 归一化每个特征向量
    norms = sqrt(sum(eigenvecsAll .^ 2, 1));  % 1×N
    norms(norms < 1e-10) = 1;  % 避免除零
    eigenvecsAll = eigenvecsAll ./ norms;  % 广播归一化

    % ---- 步骤5: 确定保留主成分数 k ----
    totalVar = sum(eigenvaluesAll);
    varRatioAll = eigenvaluesAll / totalVar;
    cumVarAll = cumsum(varRatioAll);

    if strcmp(config.mode, 'numComponents')
        k = min(config.k, N);
    else  % varianceRatio
        k = find(cumVarAll >= config.varThreshold, 1, 'first');
        if isempty(k)
            k = N;
        end
    end
    k = max(1, min(k, N));  % 限制在 [1, N]

    % ---- 步骤6: 截取前k个主成分 ----
    W = eigenvecsAll(:, 1:k);            % d×k 投影矩阵
    eigenvalues = eigenvaluesAll(1:k);    % k×1
    varRatio = varRatioAll(1:k);          % k×1
    cumVarRatio = cumVarAll(1:k);         % k×1

    % ---- 步骤7: 训练集投影 ----
    % Y = W^T * A ∈ R^(k×N)
    % 将每张训练图像从d维像素空间投影到k维特征空间
    trainFeatures = W' * A;  % k×N

    % ---- 构建输出模型 ----
    model.meanFace      = meanFace;
    model.W             = W;
    model.eigenvalues   = eigenvalues;
    model.varRatio      = varRatio;
    model.cumVarRatio   = cumVarRatio;
    model.k             = k;
    model.imgSize       = imgSize;
    model.trainFeatures = trainFeatures;
    model.d             = d;
    model.N             = N;
    model.allEigenvalues = eigenvaluesAll;
    model.allCumVarRatio = cumVarAll;
end
