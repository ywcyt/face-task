function model = ldaTrain(pcaFeatures, labels, pcaModel)
% LDATRAIN LDA/Fisherfaces 特征提取（PCA+LDA级联）
%
% 核心思想：在PCA降维后的特征空间中，LDA寻找投影方向使得
%   类间散度最大、类内散度最小，提取更具判别性的特征。
%
% 输入:
%   pcaFeatures - PCA降维后的训练特征 (k×N)，每列为一个样本
%   labels      - 训练标签 (N×1 cell)
%   pcaModel    - PCA模型（用于获取投影矩阵等信息）
%
% 输出:
%   model - LDA模型结构体:
%     .Wlda          - LDA投影矩阵 (k×(C-1))
%     .fisherfaces   - Fisherfaces在原始像素空间的表示 (d×(C-1))
%     .Sw            - 类内散度矩阵 (k×k)
%     .Sb            - 类间散度矩阵 (k×k)
%     .eigenvalues   - 广义特征值 (C-1)×1
%     .eigenvectors  - 广义特征向量 k×(C-1)
%     .C             - 类别数
%     .k             - PCA保留的维度数
%     .trainFeatures - LDA降维后的训练特征 ((C-1)×N)
%     .classMeans    - 各类在LDA空间的均值 ((C-1)×C)
%
% 线性代数知识点：
%   1. 类内散度矩阵 Sw = Σ_c Σ_i (xi_c - μc)(xi_c - μc)^T
%   2. 类间散度矩阵 Sb = Σ_c Nc(μc - μ)(μc - μ)^T
%   3. 广义特征值问题: Sb * v = λ * Sw * v
%   4. 等价于 eig(inv(Sw) * Sb)，但用广义特征值分解更稳定
%   5. LDA最多产生 C-1 个非零特征值（C为类别数）
%   6. C-11决策：Sw正则化 Sw + εI，ε=1e-6

    if iscell(labels)
        labels = categorical(labels);
    end

    classNames = categories(labels);
    C = length(classNames);
    [k, N] = size(pcaFeatures);  % k: PCA维度, N: 样本数

    % ---- 步骤1: 计算全局均值和各类均值 ----
    globalMean = mean(pcaFeatures, 2);  % k×1

    classMeans = zeros(k, C);
    classCounts = zeros(C, 1);
    for c = 1:C
        mask = labels == classNames{c};
        classCounts(c) = sum(mask);
        classMeans(:, c) = mean(pcaFeatures(:, mask), 2);
    end

    % ---- 步骤2: 计算类内散度矩阵 Sw ----
    % Sw = Σ_c Σ_{i∈c} (xi_c - μc)(xi_c - μc)^T
    % 即所有样本相对于各自类别均值的散度之和
    Sw = zeros(k, k);
    for c = 1:C
        mask = labels == classNames{c};
        Xc = pcaFeatures(:, mask);
        diff = Xc - classMeans(:, c);  % k × Nc
        Sw = Sw + diff * diff';        % 外积累加
    end

    % C-11决策：正则化，解决Sw奇异问题（小样本问题）
    epsilon = 1e-6;
    Sw = Sw + epsilon * eye(k);

    % ---- 步骤3: 计算类间散度矩阵 Sb ----
    % Sb = Σ_c Nc * (μc - μ)(μc - μ)^T
    % 度量各类均值之间的分散程度
    Sb = zeros(k, k);
    for c = 1:C
        diff = classMeans(:, c) - globalMean;  % k×1
        Sb = Sb + classCounts(c) * (diff * diff');  % 加权外积
    end

    % ---- 步骤4: 求解广义特征值问题 ----
    % Sb * v = λ * Sw * v
    % 等价于 eig(Sw\Sb) 但用广义形式更数值稳定
    [V, D] = eig(Sb, Sw);

    % 特征值为对角元素，取实部（广义特征值可能为复数）
    eigVals = real(diag(D));

    % 按特征值降序排列
    [eigVals, sortIdx] = sort(eigVals, 'descend');
    V = V(:, sortIdx);

    % LDA最多产生 C-1 个有效特征方向
    nLDA = min(C - 1, k);
    Wlda = V(:, 1:nLDA);         % k × (C-1) LDA投影矩阵
    ldaEigenvalues = eigVals(1:nLDA);

    % ---- 步骤5: 计算Fisherfaces（在原始像素空间）----
    % Fisherfaces = Wpca * Wlda
    % 将LDA投影方向从PCA空间映射回像素空间
    fisherfaces = pcaModel.W * Wlda;  % d × (C-1)

    % ---- 步骤6: 训练集LDA投影 ----
    % 将PCA特征进一步投影到LDA判别空间
    trainFeatures = Wlda' * pcaFeatures;  % (C-1) × N

    % ---- 构建输出模型 ----
    model.Wlda          = Wlda;
    model.fisherfaces   = fisherfaces;
    model.Sw            = Sw;
    model.Sb            = Sb;
    model.eigenvalues   = ldaEigenvalues;
    model.eigenvectors  = Wlda;
    model.C             = C;
    model.k             = k;
    model.nLDA          = nLDA;
    model.trainFeatures = trainFeatures;
    model.classMeans    = classMeans;
    model.classNames    = classNames;
end
