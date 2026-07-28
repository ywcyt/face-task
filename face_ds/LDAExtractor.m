classdef LDAExtractor < handle
    % LDAExtractor  LDA (Fisherfaces) 特征提取类
    %
    %   算法流程: PCA 降维后的特征 → 计算类内/类间散度矩阵 →
    %   求解广义特征值问题 eig(Sb, Sw) → 取前 (C-1) 个最大特征值
    %   对应的特征向量构成投影矩阵 W_lda
    %
    %   PCA → LDA 级联策略 (Fisherfaces 经典方法):
    %   先通过 PCA 降维消除噪声和冗余维度，使 Sw 可逆，
    %   再通过 LDA 提取判别性特征，提升分类精度。
    %
    %   属性:
    %       projectionMatrix  - LDA 投影矩阵 W_lda (k × (C-1))
    %       eigenValues       - 广义特征值 ((C-1) × 1)
    %       numClasses        - 类别数 (默认 33)
    %       numComponents     - 降维目标维数 (C-1 = 32)
    %       Sw                - 类内散度矩阵 (within-class scatter matrix)
    %       Sb                - 类间散度矩阵 (between-class scatter matrix)
    %       classMeans        - 各类别均值向量 (k × C)
    %       globalMean        - 全局均值向量 (k × 1)
    %
    %   方法:
    %       train(features, labels)             - 训练 LDA 模型
    %       project(features)                   - 投影到 LDA 特征空间
    %       getFisherfaces(eigVec_pca, imgSize) - 重构 Fisherface 图像
    %       getScatterMatrices()                - 返回 Sw, Sb
    %       getDiscriminationRatio()            - 返回判别比率
    %
    %   参考文献:
    %       Belhumeur, P. N., Hespanha, J. P., & Kriegman, D. J. (1997).
    %       Eigenfaces vs. Fisherfaces: Recognition using class specific
    %       linear projection. IEEE TPAMI, 19(7), 711-720.
    %
    %   线性代数知识点:
    %       - 散度矩阵: S = Σ (x - μ)(x - μ)^T ∈ ℝ^(d×d), 协方差矩阵的 N 倍
    %       - 广义特征值问题: Sb × v = λ × Sw × v
    %       - 类内散度 Sw: 衡量同一类样本的离散程度（希望最小化）
    %       - 类间散度 Sb: 衡量不同类均值之间的离散程度（希望最大化）
    %       - LDA 目标: 找到投影方向使 tr(W^T Sb W) / tr(W^T Sw W) 最大

    % ================================================================== %
    %                           公有属性
    % ================================================================== %
    properties
        projectionMatrix   % W_lda: LDA 投影矩阵, 尺寸为 k × (C-1)
                             % 其中 k 为 PCA 降维后的特征维数, C 为类别数
                             % 每一列是一个 LDA 方向（Fisher 判别向量）

        eigenValues         % 广义特征值, 尺寸为 (C-1) × 1
                             % 按从大到小排列, 衡量各 LDA 方向的判别能力

        numClasses          % 类别数 C (默认值 33)
                             % 对应数据集中的人员总数

        numComponents       % LDA 降维目标维数 = C - 1 (默认值 32)
                             % 因为 LDA 最多能找到 C-1 个非零广义特征值

        Sw                  % 类内散度矩阵 (within-class scatter matrix)
                             % Sw = Σ_{c=1}^{C} Σ_{i ∈ class c} (x_i - μ_c)(x_i - μ_c)^T
                             % 尺寸: k × k
                             % 含义: 各类样本围绕其类均值的散布程度之和
                             % LDA 希望最小化 Sw (同类样本尽量聚集)

        Sb                  % 类间散度矩阵 (between-class scatter matrix)
                             % Sb = Σ_{c=1}^{C} N_c (μ_c - μ)(μ_c - μ)^T
                             % 其中 N_c 为第 c 类的样本数, μ 为全局均值
                             % 尺寸: k × k
                             % 含义: 各类均值围绕全局均值的加权散布程度
                             % LDA 希望最大化 Sb (不同类尽量分开)

        classMeans          % 各类别均值向量, 尺寸为 k × C
                             % 第 j 列对应第 j 类的均值 μ_j

        globalMean          % 全局均值向量, 尺寸为 k × 1
                             % μ = (1/N) Σ_{i=1}^{N} x_i
    end

    % ================================================================== %
    %                           私有属性
    % ================================================================== %
    properties (Access = private)
        classLabels_        % 训练时保存的唯一类别标签列表 (C × 1)
                              % 用于在 project() 时保持标签映射一致
        dim_                % PCA 特征维数 (k)
    end

    % ================================================================== %
    %                           公有方法
    % ================================================================== %
    methods
        % ============================================================== %
        % 构造函数
        % ============================================================== %
        function obj = LDAExtractor(numClasses)
            % LDAExtractor 构造函数
            %
            %   输入:
            %       numClasses - 类别数 (正整数, 默认 33)
            %
            %   示例:
            %       lda = LDAExtractor();          % 默认 33 类
            %       lda = LDAExtractor(20);         % 指定 20 类

            if nargin < 1
                % 默认值: 33 类 (对应项目数据集规格)
                obj.numClasses = 33;
            else
                % 验证输入: numClasses 必须为正整数
                validateattributes(numClasses, {'numeric'}, ...
                    {'positive', 'integer', 'scalar', '>=', 2}, ...
                    'LDAExtractor', 'numClasses');
                obj.numClasses = numClasses;
            end

            % LDA 最多提取 C-1 个判别方向
            obj.numComponents = obj.numClasses - 1;

            % 初始化属性为空
            obj.projectionMatrix = [];
            obj.eigenValues      = [];
            obj.Sw               = [];
            obj.Sb               = [];
            obj.classMeans       = [];
            obj.globalMean       = [];
            obj.classLabels_     = [];
            obj.dim_             = [];
        end

        % ============================================================== %
        % train - 训练 LDA 模型
        % ============================================================== %
        function train(obj, features, labels)
            % TRAIN  训练 LDA 模型
            %
            %   对 PCA 降维后的特征进行 LDA 训练，计算类内/类间
            %   散度矩阵，求解广义特征值问题，提取判别性投影方向。
            %
            %   输入:
            %       features - PCA 降维后的训练特征矩阵 (k × N)
            %                  k: PCA 保留的主成分数
            %                  N: 训练样本总数
            %       labels   - 训练标签 (N × 1 或 1 × N)
            %                  每个元素为 1 ~ C 的整数
            %
            %   输出:
            %       无 (结果存储在对象属性中)
            %
            %   异常:
            %       样本数不足时抛出错误
            %       类别数不匹配时抛出错误
            %       Sw 接近奇异时发出警告

            % ---- 输入验证 ----

            % 检查 features 是否为数值矩阵
            if nargin < 2 || isempty(features)
                error('LDAExtractor:EmptyFeatures', ...
                      '训练特征不能为空。');
            end
            if nargin < 3 || isempty(labels)
                error('LDAExtractor:EmptyLabels', ...
                      '训练标签不能为空。');
            end

            validateattributes(features, {'numeric'}, {'2d', 'finite'}, ...
                'LDAExtractor.train', 'features');
            validateattributes(labels, {'numeric'}, {'vector', 'finite', 'integer'}, ...
                'LDAExtractor.train', 'labels');

            % 获取尺寸信息
            % features: k × N, 其中 k 为 PCA 特征维数, N 为样本总数
            [k, N] = size(features);

            % 将 labels 统一为列向量 (N × 1)
            labels = labels(:);

            % 检查样本数与标签数是否一致
            if N ~= length(labels)
                error('LDAExtractor:DimMismatch', ...
                      '特征矩阵的样本数 (%d) 与标签数 (%d) 不匹配。', ...
                      N, length(labels));
            end

            % 检查样本数是否足够
            if N < obj.numClasses
                error('LDAExtractor:InsufficientSamples', ...
                      '样本总数 (%d) 小于类别数 (%d)，无法训练 LDA。', ...
                      N, obj.numClasses);
            end

            % 保存特征维数和类别标签
            obj.dim_         = k;
            obj.classLabels_ = unique(labels);
            actualClasses    = length(obj.classLabels_);

            % 检查实际类别数是否与设定的 numClasses 一致
            if actualClasses ~= obj.numClasses
                error('LDAExtractor:ClassMismatch', ...
                      '数据中的实际类别数 (%d) 与设定的类别数 (%d) 不一致。', ...
                      actualClasses, obj.numClasses);
            end

            % ---- 步骤1: 计算全局均值 ----
            % 全局均值: μ = (1/N) * Σ_{i=1}^{N} x_i
            % 物理意义: 所有训练样本的中心点
            obj.globalMean = mean(features, 2);  % k × 1

            % ---- 步骤2: 初始化散度矩阵 ----
            % Sw: 类内散度矩阵 (k × k)
            % Sb: 类间散度矩阵 (k × k)
            Sw = zeros(k, k);
            Sb = zeros(k, k);

            % classMeans: 各类均值 (k × C)
            obj.classMeans = zeros(k, obj.numClasses);

            % ---- 步骤3: 按类别计算 ----
            for c = 1:obj.numClasses
                % 获取第 c 类的所有样本索引
                classIdx = (labels == obj.classLabels_(c));

                % 获取第 c 类的样本数 N_c
                Nc = sum(classIdx);

                if Nc == 0
                    warning('LDAExtractor:EmptyClass', ...
                            '第 %d 类没有样本，请检查标签。', c);
                    continue;
                end

                % 提取第 c 类的所有样本: k × N_c
                classSamples = features(:, classIdx);

                % 计算第 c 类的均值向量: μ_c = (1/N_c) * Σ x_i
                % 尺寸: k × 1
                mu_c = mean(classSamples, 2);
                obj.classMeans(:, c) = mu_c;

                % ---- 计算类内散度 Sw ----
                % Sw_c = Σ_{i ∈ class c} (x_i - μ_c)(x_i - μ_c)^T
                % 这是一个 k × k 的对称半正定矩阵
                % 物理意义: 第 c 类样本围绕其类均值的散布程度
                %
                % 向量化实现避免循环:
                % 先中心化: centered = classSamples - μ_c (k × N_c)
                % 然后: Sw_c = centered * centered^T
                centered = classSamples - mu_c;                 % k × N_c
                Sw = Sw + (centered * centered');               % 累加各类 Sw_c

                % ---- 计算类间散度 Sb ----
                % Sb 的累加项: N_c * (μ_c - μ)(μ_c - μ)^T
                % 物理意义: 第 c 类的均值与全局均值的偏离程度,
                %           用 N_c 加权 (样本越多的类影响越大)
                diffMean = mu_c - obj.globalMean;               % k × 1
                Sb = Sb + Nc * (diffMean * diffMean');          % k × k
            end

            % 保存散度矩阵
            obj.Sw = Sw;
            obj.Sb = Sb;

            % ---- 步骤4: 求解广义特征值问题 ----
            % LDA 的核心: 找到投影方向 v 使得判别准则 J(v) 最大
            %
            %   J(v) = (v^T * Sb * v) / (v^T * Sw * v)
            %
            % 即最大化类间散度与类内散度的比值。
            % 这等价于求解广义特征值问题:
            %
            %   Sb * v = λ * Sw * v
            %
            % 其中 λ 为广义特征值, v 为对应的广义特征向量。
            %
            % 方法一 (推荐): 使用 MATLAB 的 eig(A, B) 直接求解
            %   [V, D] = eig(Sb, Sw)
            %   数值稳定性优于显式计算 inv(Sw) * Sb
            %
            % 方法二 (等价): 显式计算 inv(Sw) * Sb 再求特征值
            %   当 Sw 可逆时: [V, D] = eig(inv(Sw) * Sb)
            %   原理: Sb * v = λ * Sw * v  →  Sw^{-1} * Sb * v = λ * v

            % 检查 Sw 是否接近奇异
            % 在 PCA 降维后 (k ≤ N - C), Sw 通常是满秩可逆的
            % 但如果 k 过大或样本不足, Sw 仍可能奇异
            rcondSw = rcond(Sw);
            if rcondSw < 1e-10
                warning('LDAExtractor:SingularSw', ...
                        ['类内散度矩阵 Sw 接近奇异 (rcond = %e)。\n', ...
                         '建议增大 PCA 降维维数或增加训练样本。\n', ...
                         '正在使用正则化方法 (Sw + εI) 以保证数值稳定性。'], ...
                        rcondSw);
                % 使用 Tikhonov 正则化: Sw ← Sw + ε * I
                % 保证最小 ε = 1e-6，即使 Sw 为零矩阵也能稳定求解
                epsilon = max(1e-6 * max(eig(Sw), [], 'all'), 1e-6);
                Sw = Sw + epsilon * eye(k);
            end

            try
                % 使用 eig(A, B) 求解广义特征值问题
                % [V, D] = eig(Sb, Sw)  →  Sb * V = Sw * V * D
                [V, D] = eig(obj.Sb, Sw);
            catch ME
                error('LDAExtractor:EigFailed', ...
                      ['广义特征值求解失败: %s\n', ...
                       '请检查输入数据是否有效 (如特征矩阵是否包含 NaN/Inf)。'], ...
                      ME.message);
            end

            % ---- 步骤5: 提取前 (C-1) 个判别方向 ----
            % 从对角矩阵 D 中提取广义特征值到向量
            eigVals = real(diag(D));    % 取实部（理论上应为实数）
            eigVecs = real(V);          % 对应的特征向量

            % 按特征值从大到小排序
            [obj.eigenValues, sortIdx] = sort(eigVals, 'descend');

            % 最多保留 C-1 个非零广义特征值
            % 因为 Sb 的秩 ≤ C-1 (C 个均值向量张成的空间最多 C-1 维)
            maxDims = min(obj.numComponents, length(obj.eigenValues));

            % 取前 maxDims 个特征向量构成投影矩阵
            % W_lda 的每一列是一个 Fisher 判别方向
            obj.projectionMatrix = eigVecs(:, sortIdx(1:maxDims));

            % 截断特征值
            obj.eigenValues = obj.eigenValues(1:maxDims);

            % 确保投影矩阵的每一列都是单位向量 (标准化)
            for i = 1:maxDims
                norm_i = norm(obj.projectionMatrix(:, i));
                if norm_i > eps
                    obj.projectionMatrix(:, i) = ...
                        obj.projectionMatrix(:, i) / norm_i;
                end
            end
        end

        % ============================================================== %
        % project - 投影到 LDA 特征空间
        % ============================================================== %
        function projected = project(obj, features)
            % PROJECT  将特征投影到 LDA 特征空间
            %
            %   投影公式: Y = W_lda^T * X
            %   其中 W_lda 为 LDA 投影矩阵, X 为 PCA 降维后的特征
            %
            %   输入:
            %       features - PCA 降维后的特征矩阵 (k × N)
            %                  (k: PCA 特征维数, N: 样本数)
            %
            %   输出:
            %       projected - LDA 特征空间中的投影结果 (m × N)
            %                   m = C-1, 即 LDA 降维后的维数
            %
            %   异常:
            %       模型未训练时抛出错误
            %       特征维数不匹配时抛出错误

            % 检查模型是否已训练
            if isempty(obj.projectionMatrix)
                error('LDAExtractor:ModelNotTrained', ...
                      'LDA 模型尚未训练，请先调用 train() 方法。');
            end

            % 检查输入
            if nargin < 2 || isempty(features)
                error('LDAExtractor:EmptyFeatures', ...
                      '待投影的特征不能为空。');
            end

            validateattributes(features, {'numeric'}, {'2d', 'finite'}, ...
                'LDAExtractor.project', 'features');

            % 检查特征维数是否匹配
            [k, N] = size(features);
            if k ~= obj.dim_
                error('LDAExtractor:DimMismatch', ...
                      '输入特征维数 (%d) 与训练时 (%d) 不匹配。', ...
                      k, obj.dim_);
            end

            % ---- LDA 投影 ----
            % Y = W_lda^T * X
            % W_lda: k × m, features: k × N
            % Y: m × N, 其中 m = C-1
            %
            % 物理意义: 将每个样本从 k 维 PCA 空间映射到
            % m 维 LDA 判别空间，在该空间中类间分离度最大、
            % 类内紧凑度最小。
            projected = obj.projectionMatrix' * features;
        end

        % ============================================================== %
        % getFisherfaces - 重构 Fisherface 图像
        % ============================================================== %
        function fisherfaceImgs = getFisherfaces(obj, eigenVectors_pca, imgSize)
            % GETFISHERFACES  重构 Fisherface (LDA 特征脸) 图像
            %
            %   Fisherface 是 LDA 判别方向在原始图像空间中的可视化。
            %   因为 LDA 是在 PCA 降维后的空间训练的，所以需要先将
            %   LDA 特征向量映射回 PCA 特征向量空间，再重塑为图像。
            %
            %   重构公式: fisherface_i = W_pca * W_lda(:, i)
            %   其中 W_pca 是 PCA 特征向量矩阵, W_lda 是 LDA 投影矩阵
            %
            %   输入:
            %       eigenVectors_pca - PCA 特征向量矩阵 (d × k)
            %                          每列为 PCA 特征向量 (特征脸)
            %                          d: 原始图像像素数 (如 64×64=4096)
            %                          k: PCA 保留的主成分数
            %       imgSize          - 原始图像尺寸 [height, width]
            %                          如 [64, 64]
            %
            %   输出:
            %       fisherfaceImgs   - Fisherface 图像数组 (h × w × m)
            %                          m = C-1, h = imgSize(1), w = imgSize(2)

            % ---- 输入验证 ----
            if nargin < 2 || isempty(eigenVectors_pca)
                error('LDAExtractor:EmptyPCAData', ...
                      'PCA 特征向量 (eigenVectors_pca) 不能为空。');
            end
            if nargin < 3 || isempty(imgSize)
                error('LDAExtractor:EmptyImgSize', ...
                      '图像尺寸 (imgSize) 不能为空。');
            end

            if isempty(obj.projectionMatrix)
                error('LDAExtractor:ModelNotTrained', ...
                      'LDA 模型尚未训练，请先调用 train() 方法。');
            end

            validateattributes(eigenVectors_pca, {'numeric'}, {'2d', 'finite'}, ...
                'LDAExtractor.getFisherfaces', 'eigenVectors_pca');
            validateattributes(imgSize, {'numeric'}, ...
                {'vector', 'numel', 2, 'positive', 'integer'}, ...
                'LDAExtractor.getFisherfaces', 'imgSize');

            % 检查 PCA 特征向量维数是否匹配
            % eigenVectors_pca: d × k, projectionMatrix: k × m
            [d, k_pca] = size(eigenVectors_pca);
            [k_lda, m] = size(obj.projectionMatrix);

            if k_pca ~= k_lda
                error('LDAExtractor:DimMismatch', ...
                      ['PCA 特征向量维数 (%d) 与 LDA 投影矩阵维数 (%d) 不匹配。\n', ...
                       '请确保使用同一组 PCA 参数。'], ...
                      k_pca, k_lda);
            end

            % ---- 重构 Fisherface ----
            % 将 LDA 判别方向从 PCA 空间映射回原始图像空间:
            %   fisherface_i = W_pca * w_lda_i
            % 其中 w_lda_i 是 LDA 投影矩阵的第 i 列
            %
            % 物理意义: Fisherface 显示了 LDA 判别方向
            % 在原始图像空间中的"模式"，越亮的区域表示该
            % 像素对类别判别贡献越大。
            rawFisherfaces = eigenVectors_pca * obj.projectionMatrix;

            % 归一化每个 Fisherface 到 [0, 1] 范围以便显示
            h = imgSize(1);
            w = imgSize(2);
            fisherfaceImgs = zeros(h, w, m);

            for i = 1:m
                % 取出第 i 个 Fisherface 向量 (d × 1)
                fisherVec = rawFisherfaces(:, i);

                % 重塑为图像
                fisherImg = reshape(fisherVec, h, w);

                % 归一化到 [0, 1] 用于显示
                minVal = min(fisherImg(:));
                maxVal = max(fisherImg(:));
                if maxVal > minVal
                    fisherImg = (fisherImg - minVal) / (maxVal - minVal);
                else
                    fisherImg = zeros(h, w);
                end

                fisherfaceImgs(:, :, i) = fisherImg;
            end
        end

        % ============================================================== %
        % getScatterMatrices - 返回散度矩阵
        % ============================================================== %
        function [Sw_out, Sb_out] = getScatterMatrices(obj)
            % GETSCATTERMATRICES  返回类内/类间散度矩阵
            %
            %   输出:
            %       Sw_out - 类内散度矩阵 (k × k)
            %       Sb_out - 类间散度矩阵 (k × k)
            %
            %   异常:
            %       模型未训练时抛出错误

            if isempty(obj.Sw) || isempty(obj.Sb)
                error('LDAExtractor:ModelNotTrained', ...
                      'LDA 模型尚未训练，请先调用 train() 方法。');
            end

            Sw_out = obj.Sw;
            Sb_out = obj.Sb;
        end

        % ============================================================== %
        % getDiscriminationRatio - 判别比率
        % ============================================================== %
        function ratio = getDiscriminationRatio(obj)
            % GETDISCRIMINATIONRATIO  返回判别比率
            %
            %   判别比率 = 最大广义特征值 / 最小广义特征值
            %
            %   该比率衡量 LDA 投影空间的判别能力:
            %   - 比率越大 → 判别方向上的类间/类内分离越明显
            %   - 比率接近 1 → 所有判别方向贡献接近，可能
            %     需要检查特征提取质量
            %
            %   输出:
            %       ratio - 判别比率 (标量)
            %               如果特征值全为零返回 0

            if isempty(obj.eigenValues)
                error('LDAExtractor:ModelNotTrained', ...
                      'LDA 模型尚未训练，请先调用 train() 方法。');
            end

            if isempty(obj.eigenValues) || all(obj.eigenValues == 0)
                ratio = 0;
                return;
            end

            maxEig = max(obj.eigenValues);
            minEig = min(obj.eigenValues);

            if minEig < eps
                % 最小特征值接近零时，返回最大特征值作为参考
                warning('LDAExtractor:ZeroEigenValue', ...
                        ['最小广义特征值接近零，判别比率趋于无穷。\n', ...
                         '返回最大特征值 (%.4e) 作为参考。'], maxEig);
                ratio = maxEig;
            else
                ratio = maxEig / minEig;
            end
        end

        % ============================================================== %
        % disp - 重载显示方法
        % ============================================================== %
        function disp(obj)
            % DISP  定制 LDAExtractor 对象的显示信息

            fprintf('  LDAExtractor (Fisherfaces) - 属性摘要:\n');
            fprintf('    类别数 (numClasses):      %d\n', obj.numClasses);
            fprintf('    LDA 维数 (numComponents):  %d\n', obj.numComponents);
            if ~isempty(obj.projectionMatrix)
                fprintf('    投影矩阵尺寸:             %d × %d\n', ...
                    size(obj.projectionMatrix, 1), size(obj.projectionMatrix, 2));
                fprintf('    特征值数量:               %d\n', length(obj.eigenValues));
                if ~isempty(obj.eigenValues)
                    fprintf('    最大特征值:               %.4e\n', max(obj.eigenValues));
                    fprintf('    最小特征值:               %.4e\n', min(obj.eigenValues));
                end
            else
                fprintf('    训练状态:                 未训练\n');
            end
        end
    end

    % ================================================================== %
    %                           私有方法
    % ================================================================== %
    methods (Access = private)
        % ============================================================== %
        % validateTrained - 检查是否已训练
        % ============================================================== %
        function tf = validateTrained(obj, callerName)
            % validateTrained  检查模型是否已训练
            %
            %   输入:
            %       callerName - 调用方法名 (用于错误信息)
            %
            %   输出:
            %       tf - true (已训练) / 抛出错误 (未训练)

            if isempty(obj.projectionMatrix)
                error('LDAExtractor:ModelNotTrained', ...
                      'LDA 模型尚未训练，无法调用 %s()。请先调用 train() 方法。', ...
                      callerName);
            end
            tf = true;
        end
    end
end
