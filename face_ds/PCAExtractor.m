classdef PCAExtractor < handle
    %PCAExtractor PCA特征提取类（使用SVD技巧优化 d >> N 场景）
    %   ------------------------------------------------------------------------
    %   功能：对高维人脸数据进行主成分分析（Principal Component Analysis）降维。
    %   使用SVD小矩阵技巧，在样本数远小于像素维度时大幅降低计算开销。
    %
    %   线性代数知识点：
    %     1. 协方差矩阵（Covariance Matrix）：衡量数据各维度之间相关性的矩阵。
    %        对于中心化数据矩阵 A (d×N)，协方差矩阵为 C = (1/N) * A * A^T (d×d)。
    %
    %     2. 特征值分解（Eigenvalue Decomposition）：将方阵分解为特征值和特征向量。
    %        协方差矩阵 C 的特征向量构成主成分方向，特征值大小代表该方向上的方差。
    %
    %     3. SVD小矩阵技巧（SVD Trick）：当 d >> N 时，计算 N×N 矩阵 A^T * A
    %        的特征值分解而非 d×d 的 A * A^T，显著降低计算量。
    %
    %     4. 基变换（Basis Transformation）：将原始像素空间中的数据投影到
    %        特征脸空间（PCA子空间），实现降维与去相关。
    %   ------------------------------------------------------------------------

    properties (SetAccess = private, GetAccess = public)
        % 平均脸（Mean Face）
        % ψ = (1/N) * Σ(xi)，所有训练样本在像素空间中的均值。
        % 维度: d×1，其中 d = 图像像素总数。
        meanFace (:, 1) double {mustBeReal}

        % 特征向量矩阵（Eigenvectors / Principal Components）
        % 协方差矩阵的前 k 个最大特征值对应的特征向量（主成分）。
        % 每一列是一个特征向量，按对应特征值从大到小排列。
        % 维度: d×k，其中 k = 保留的主成分个数。
        eigenVectors (:, :) double {mustBeReal}

        % 特征值列向量（Eigenvalues）
        % 前 k 个最大特征值，按降序排列。
        % λi 表示第 i 个主成分方向上数据的方差大小。
        % 维度: k×1。
        eigenValues (:, 1) double {mustBeReal}

        % 保留的主成分个数（Number of Components）
        % 即 k 值，由训练时通过 'fixed' 模式或 'variance' 模式确定。
        numComponents (1, 1) double {mustBeInteger, mustBePositive} = 1

        % 方差贡献率（Variance Explained Ratio）
        % varianceRatio(i) = λi / Σ(λj)，表示第 i 个主成分
        % 解释的总方差比例。
        % 维度: k×1。
        varianceRatio (:, 1) double {mustBeReal, mustBeNonnegative}

        % 累计方差贡献率（Cumulative Variance Ratio）
        % cumulativeRatio(i) = Σ_{j=1}^{i} varianceRatio(j)
        % 表示前 i 个主成分累计解释的总方差比例。
        % 维度: k×1。
        cumulativeRatio (:, 1) double {mustBeReal, mustBeNonnegative}
    end

    properties (SetAccess = private, GetAccess = private)
        % 图像原始尺寸（用于重建平均脸图像）
        imgSize (1, 2) double {mustBeInteger, mustBePositive} = [64, 64]

        % 训练是否已完成标志位
        isTrained (1, 1) logical = false

        % 原始数据的总像素维度 d
        dataDimension (1, 1) double {mustBeInteger, mustBePositive} = 1

        % 中心化矩阵的Frobenius范数平方（用于计算方差比）
        totalVariance (1, 1) double {mustBeReal} = 0
    end

    % =========================================================================
    % 公开方法
    % =========================================================================
    methods (Access = public)

        function obj = PCAExtractor()
            %PCAExtractor 构造函数
            %   创建一个空的PCAExtractor对象，需调用 train() 方法完成训练。
            %   示例:
            %       pca = PCAExtractor();
            %       pca.train(trainData, 50, 'fixed');
            obj.isTrained = false;
        end

        % -----------------------------------------------------------------
        function train(obj, dataMatrix, kOrThreshold, mode)
            %TRAIN 训练PCA模型（核心算法）
            %   ------------------------------------------------------------------------
            %   输入参数:
            %       dataMatrix   : 训练数据矩阵，维度 d×N。
            %                      d = 每张图像拉直后的像素数，N = 训练样本数。
            %                      每列是一个样本（一张人脸图像）。
            %       kOrThreshold : 当 mode='fixed' 时，指定保留的主成分个数 k（正整数）；
            %                      当 mode='variance' 时，指定方差阈值（0<阈值≤1）。
            %       mode         : 字符串，可选 'fixed' 或 'variance'。
            %                      'fixed'    — 直接指定保留 k 个主成分。
            %                      'variance' — 根据累计方差贡献率自动确定 k，
            %                                   使得 cumulativeRatio >= 阈值。
            %   ------------------------------------------------------------------------
            %   算法流程（SVD小矩阵技巧）:
            %      步骤1 — 中心化：计算平均脸 ψ，构造中心化矩阵 A = X - ψ。
            %      步骤2 — 小矩阵协方差：计算 C_tilde = A^T * A (N×N) 而非 A*A^T (d×d)。
            %      步骤3 — 特征值分解：对 C_tilde 进行 [V, D] = eig(C_tilde)。
            %      步骤4 — 特征向量恢复：u_i = A * v_i / ||A * v_i||。
            %      步骤5 — 排序与截断：按特征值降序排列，取前 k 个主成分。
            %   ------------------------------------------------------------------------
            %   示例:
            %       pca.train(data, 50, 'fixed');         % 保留前50个主成分
            %       pca.train(data, 0.95, 'variance');    % 保留95%方差
            %   ------------------------------------------------------------------------

            % ---------- 输入校验 ----------
            validateattributes(dataMatrix, {'double'}, {'2d', 'real', 'finite'}, ...
                'train', 'dataMatrix');
            narginchk(4, 4);

            [d, N] = size(dataMatrix);

            if d < 2 || N < 2
                error('PCAExtractor:InsufficientData', ...
                    '训练数据至少需要2个样本和2个像素维度。当前 d=%d, N=%d', d, N);
            end

            % 记录原始数据维度（用于外部重建检查）
            obj.dataDimension = d;

            % ---------- 步骤1: 中心化（Centering）----------
            % 计算平均脸 ψ（Mean Face）:
            %   将每张图像看作高维空间中的一个点（列向量），
            %   平均脸就是所有点在每个维度上的均值。从几何角度,
            %   这是将坐标系原点平移到数据分布的中心。
            obj.meanFace = mean(dataMatrix, 2);   % 沿行方向求均值，得到 d×1

            % 中心化矩阵 A = [x1-ψ, x2-ψ, ..., xN-ψ]
            %   将数据平移使均值为零，这是PCA的前提 —— 协方差矩阵
            %   的定义要求数据已中心化。
            A = dataMatrix - obj.meanFace;   % d×N 矩阵

            % 保存总方差（用于后续计算方差贡献率）
            % 总方差 = trace(A * A^T) = sum of eigenvalues
            obj.totalVariance = sum(A(:).^2);   % 等价于 trace(A'*A)，更数值稳定

            % ---------- SVD小矩阵技巧（核心优化） ----------
            % 传统方法：
            %   协方差矩阵 C = (1/N) * A * A^T ∈ R^(d×d)
            %   对 C 进行特征值分解 O(d^3)，d=4096时尚可，但若d更大则不可行。
            %
            % SVD技巧（d >> N 优化）：
            %   不需要直接构造 d×d 的协方差矩阵！
            %   转而计算 N×N 的小矩阵：
            %     C_tilde = A^T * A ∈ R^(N×N)
            %   对 C_tilde 进行特征值分解，复杂度 O(N^3)，N<<d 时大幅降低。
            %
            % 数学原理：
            %   设 v 是 A^T*A 的特征向量，对应特征值 λ，即：
            %     (A^T * A) * v = λ * v
            %   左乘 A：
            %     A * (A^T * A) * v = λ * A * v
            %     (A * A^T) * (A * v) = λ * (A * v)
            %   可见 A*v 是 A*A^T 的特征向量，对应相同特征值 λ！
            %   因此只需对 A^T*A (N×N) 做特征分解，再用 u = A*v 恢复原始空间特征向量。

            % 步骤2/3: 计算小矩阵并进行特征值分解
            %   C_tilde = A^T * A ∈ R^(N×N)
            %   使用 'eig' 而非 'svd' 以更清晰地展示特征值分解概念。
            C_tilde = A' * A;        % N×N，小矩阵！
            [V, D] = eig(C_tilde);   % V: N×N 特征向量矩阵，D: N×N 对角阵（特征值）

            % 步骤4: 从对角矩阵 D 中提取特征值列向量
            eigenvals = diag(D);      % N×1，对应 A^T*A 的特征值

            % 按特征值降序排列（eig 默认升序）
            [eigenvals, sortIdx] = sort(eigenvals, 'descend');
            V = V(:, sortIdx);        % 对应调整特征向量顺序

            % 数值保护：将接近零的特征值置零（防止负数舍入误差）
            eigenvals(eigenvals < 0) = 0;

            % ---------- 步骤4续: 特征向量恢复（Recover Eigenvectors）----------
            % 从 A^T*A 的特征向量 v_i 恢复协方差矩阵 A*A^T 的特征向量 u_i：
            %   u_i = A * v_i / ||A * v_i||
            % 其中分母 ||A * v_i|| = sqrt(λ_i) 是归一化因子。
            %
            % 解释：A^T*A 与 A*A^T 的非零特征值完全相同，
            % 特征向量通过 A 线性映射相关联。
            % 这本质上是SVD的另一种形式：A = U * Σ * V^T，
            % 其中 U 的列就是我们要找的主方向（特征脸）。

            % 初始化特征向量矩阵（d×N）
            allEigenvecs = zeros(d, N);

            for i = 1:N
                if eigenvals(i) > eps * max(eigenvals)
                    % u_i = A * v_i / sqrt(λ_i)
                    normFactor = sqrt(eigenvals(i));
                    allEigenvecs(:, i) = (A * V(:, i)) / normFactor;
                else
                    % 零特征值对应的方向无方差信息，置零
                    allEigenvecs(:, i) = zeros(d, 1);
                end
            end

            % ---------- 步骤5: 确定主成分个数 k ----------
            k = obj.determineNumComponents(eigenvals, kOrThreshold, mode);
            obj.numComponents = k;

            % 截断：保留前 k 个最大特征值对应的特征向量和特征值
            obj.eigenVectors = allEigenvecs(:, 1:k);   % d×k
            obj.eigenValues  = eigenvals(1:k);          % k×1

            % ---------- 计算方差贡献率 ----------
            % 第 i 个主成分的方差贡献率：
            %   varianceRatio(i) = λi / Σ(λj)
            % 表示该主成分解释的方差占总方差的比例。
            % 累计贡献率 cumulativeRatio(i) = Σ_{j=1}^{i} varianceRatio(j)
            obj.varianceRatio   = obj.eigenValues / sum(eigenvals);
            obj.cumulativeRatio = cumsum(obj.varianceRatio);

            % 标记训练完成
            obj.isTrained = true;
        end

        % -----------------------------------------------------------------
        function coeffs = project(obj, dataMatrix)
            %PROJECT 将数据投影到PCA特征空间
            %   ------------------------------------------------------------------------
            %   功能：将输入数据（原始像素空间）投影到PCA子空间（特征脸空间）。
            %   这是基变换（Basis Transformation）的过程：
            %     原始坐标系（像素基） → 新坐标系（特征脸基）
            %   在新坐标系中，前几个坐标轴（主成分）保留了数据最大的方差信息。
            %
            %   数学公式：
            %     Y = W^T * (X - ψ)
            %     其中 W = eigenVectors (d×k), ψ = meanFace (d×1)
            %     X: 待投影数据 (d×M), Y: 投影结果 (k×M)
            %
            %   输入参数:
            %       dataMatrix : 待投影数据矩阵，维度 d×M。
            %                    d 必须与训练时一致（像素总数），
            %                    M 为待投影样本数。
            %
            %   返回值:
            %       coeffs : PCA系数矩阵，维度 k×M。
            %                每列是一个样本在PCA子空间中的坐标表示
            %                （即该样本在特征脸基下的系数向量）。
            %   ------------------------------------------------------------------------
            %   示例:
            %       coeffs = pca.project(testData);
            %   ------------------------------------------------------------------------

            obj.assertTrained();

            [d, M] = size(dataMatrix);
            if d ~= obj.dataDimension
                error('PCAExtractor:DimensionMismatch', ...
                    '输入数据维度 d=%d 与训练数据维度 d=%d 不一致。', ...
                    d, obj.dataDimension);
            end

            % 中心化（减去训练集的平均脸）
            centered = dataMatrix - obj.meanFace;   % d×M

            % 投影：Y = W^T * (X - ψ)
            %   将每个样本从原始的 d 维像素空间映射到 k 维特征脸空间。
            %   W^T 的每一行是一个特征脸（主成分方向），
            %   投影系数是原始向量在各特征脸方向上的投影长度。
            coeffs = obj.eigenVectors' * centered;   % k×M
        end

        % -----------------------------------------------------------------
        function recon = reconstruct(obj, coeffs)
            %RECONSTRUCT 从PCA系数重建原始空间图像
            %   ------------------------------------------------------------------------
            %   功能：将PCA子空间中的系数向量投影回原始像素空间（逆变换）。
            %   这是基变换的逆过程：
            %     特征脸系数 → 原始像素空间的图像
            %
            %   数学公式：
            %     X_recon = ψ + W * Y
            %     其中 ψ = meanFace (d×1), W = eigenVectors (d×k)
            %           Y: PCA系数 (k×M)
            %           X_recon: 重建图像 (d×M)
            %
            %   若使用全部特征向量（k=N-1），则重建是精确的。
            %   若只使用前 k 个主成分，重建是原始图像在PCA子空间
            %   上的最佳逼近（均方误差意义下）。
            %
            %   输入参数:
            %       coeffs : PCA系数矩阵，维度 k×M。
            %                k 必须等于训练时的 numComponents，
            %                M 为待重建样本数。
            %
            %   返回值:
            %       recon : 重建数据矩阵，维度 d×M。
            %               每列是一张重建后的图像（列向量形式）。
            %   ------------------------------------------------------------------------
            %   示例:
            %       recon = pca.reconstruct(coeffs);
            %   ------------------------------------------------------------------------

            obj.assertTrained();

            [k, M] = size(coeffs);
            if k ~= obj.numComponents
                error('PCAExtractor:ComponentMismatch', ...
                    '输入系数维度 k=%d 与训练的 numComponents=%d 不一致。', ...
                    k, obj.numComponents);
            end

            % 重建：X_recon = ψ + W * Y
            recon = obj.meanFace + obj.eigenVectors * coeffs;   % d×M
        end

        % -----------------------------------------------------------------
        function eigenFaces = getEigenFaces(obj, numComponents)
            %GETEIGENFACES 获取特征脸（Eigenfaces）元胞数组
            %   ------------------------------------------------------------------------
            %   功能：将特征向量（以列向量形式存储的 eigenVectors）重塑为原始图像尺寸，
            %   并以元胞数组形式返回，便于可视化展示。
            %
            %   特征脸的意义：
            %     每个特征向量本质上是像素空间中的一个"方向"。
            %     将其重塑为图像大小后，看起来像一张"脸"，
            %     故称为"特征脸"（Eigenface）。
            %     第一张特征脸对应最大方差方向，通常反映整体光照，
            %     后续特征脸反映越来越精细的面部结构差异。
            %
            %   输入参数:
            %       numComponents : 需要返回的特征脸数量（正整数，≤ numComponents）。
            %                       默认返回全部。
            %
            %   返回值:
            %       eigenFaces : 元胞数组，每个元素是一张特征脸图像矩阵。
            %                   图像尺寸为训练前设定的 imgSize。
            %   ------------------------------------------------------------------------
            %   示例:
            %       faces = pca.getEigenFaces(25);   % 返回前25张特征脸
            %       imshow(faces{1});                % 显示第一张特征脸
            %   ------------------------------------------------------------------------

            obj.assertTrained();

            if nargin < 2
                numComponents = obj.numComponents;
            end

            validateattributes(numComponents, {'numeric'}, ...
                {'scalar', 'integer', 'positive', '<=', obj.numComponents}, ...
                'getEigenFaces', 'numComponents');

            % 确定 imgSize：若未设置，从 meanFace 长度推测正方形
            if isempty(obj.imgSize)
                d = numel(obj.meanFace);
                sideLen = round(sqrt(d));
                obj.imgSize = [sideLen, sideLen];
            end

            h = obj.imgSize(1);
            w = obj.imgSize(2);

            eigenFaces = cell(numComponents, 1);
            for i = 1:numComponents
                % 取第 i 个特征向量（第 i 个主成分）
                vec = obj.eigenVectors(:, i);

                % 重塑为图像尺寸
                eigenFace = reshape(vec, h, w);

                % 归一化到 [0, 1] 区间便于显示
                faceMin = min(eigenFace(:));
                faceMax = max(eigenFace(:));
                if faceMax > faceMin
                    eigenFace = (eigenFace - faceMin) / (faceMax - faceMin);
                end

                eigenFaces{i} = eigenFace;
            end
        end

        % -----------------------------------------------------------------
        function meanFaceImg = getMeanFace(obj)
            %GETMEANFACE 获取平均脸图像（reshaped to imgSize）
            %   ------------------------------------------------------------------------
            %   功能：将平均脸列向量重塑为原始图像尺寸的二维矩阵。
            %   平均脸是所有训练样本在像素空间的均值图像，
            %   反映了数据集的"平均人脸"面貌。
            %
            %   返回值:
            %       meanFaceImg : 平均脸图像矩阵，尺寸 imgSize。
            %   ------------------------------------------------------------------------
            %   示例:
            %       img = pca.getMeanFace();
            %       imshow(img);
            %   ------------------------------------------------------------------------

            obj.assertTrained();

            % 确定 imgSize
            if isempty(obj.imgSize)
                d = numel(obj.meanFace);
                sideLen = round(sqrt(d));
                obj.imgSize = [sideLen, sideLen];
            end

            h = obj.imgSize(1);
            w = obj.imgSize(2);

            meanFaceImg = reshape(obj.meanFace, h, w);

            % 归一化到 [0, 1] 便于显示
            mMin = min(meanFaceImg(:));
            mMax = max(meanFaceImg(:));
            if mMax > mMin
                meanFaceImg = (meanFaceImg - mMin) / (mMax - mMin);
            end
        end

        % -----------------------------------------------------------------
        function [evals, vratio, cratio] = getVarianceProfile(obj)
            %GETVARIANCERATIO 获取方差贡献率信息
            %   ------------------------------------------------------------------------
            %   功能：返回特征值、方差贡献率和累计方差贡献率。
            %   这些信息用于：
            %     1. 决定保留多少个主成分（肘部法则或阈值法）
            %     2. 绘制方差贡献率曲线（Scree Plot）
            %     3. 评估降维效果 —— 前k个主成分保留了多少原始信息
            %
            %   返回值:
            %       evals  : 特征值列向量，k×1，按降序排列
            %       vratio : 方差贡献率列向量，k×1，vratio(i) = λi/Σλj
            %       cratio : 累计方差贡献率列向量，k×1
            %   ------------------------------------------------------------------------
            %   示例:
            %       [ev, vr, cr] = pca.getVarianceProfile();
            %       bar(vr);                % 绘制方差贡献率柱状图
            %       hold on; plot(cr);      % 叠加累计贡献率曲线
            %   ------------------------------------------------------------------------

            obj.assertTrained();

            evals  = obj.eigenValues;
            vratio = obj.varianceRatio;
            cratio = obj.cumulativeRatio;
        end

        % -----------------------------------------------------------------
        function setImageSize(obj, h, w)
            %SETIMAGESIZE 设置图像原始尺寸
            %   设置图像的高度和宽度，用于 getMeanFace() 和 getEigenFaces()
            %   正确重塑列向量为二维图像。
            %
            %   输入参数:
            %       h : 图像高度（像素）
            %       w : 图像宽度（像素）
            %   ------------------------------------------------------------------------
            %   示例:
            %       pca.setImageSize(64, 64);
            %   ------------------------------------------------------------------------

            validateattributes(h, {'numeric'}, {'scalar', 'integer', 'positive'}, ...
                'setImageSize', 'h');
            validateattributes(w, {'numeric'}, {'scalar', 'integer', 'positive'}, ...
                'setImageSize', 'w');

            obj.imgSize = [h, w];
        end
    end

    % =========================================================================
    % 私有方法
    % =========================================================================
    methods (Access = private)

        function k = determineNumComponents(obj, eigenvals, kOrThreshold, mode)
            %DETERMINENUMCOMPONENTS 确定保留的主成分个数
            %   根据 'fixed' 或 'variance' 模式确定 k 值。

            N = length(eigenvals);

            switch lower(mode)
                case 'fixed'
                    % 'fixed' 模式：直接使用指定的 k 值
                    k = round(kOrThreshold);
                    validateattributes(k, {'numeric'}, ...
                        {'scalar', 'integer', 'positive', '<=', N}, ...
                        'train', 'k (fixed mode)');

                case 'variance'
                    % 'variance' 模式：根据方差贡献率阈值自动确定 k
                    % 累计方差占比 = Σλ_i / Σλ_all，选择使累计占比 ≥ 阈值的最小 k
                    validateattributes(kOrThreshold, {'numeric'}, ...
                        {'scalar', 'real', '>', 0, '<=', 1}, ...
                        'train', 'threshold (variance mode)');

                    threshold = kOrThreshold;
                    totalEig = sum(eigenvals);

                    if totalEig < eps
                        error('PCAExtractor:ZeroVariance', ...
                            '数据总方差为零，无法进行PCA。请检查输入数据。');
                    end

                    % 计算累计方差占比
                    cumRatio = cumsum(eigenvals) / totalEig;

                    % 找到第一个使累计占比 ≥ 阈值的位置
                    k = find(cumRatio >= threshold, 1, 'first');

                    if isempty(k)
                        % 理论上不会发生（阈值 ≤ 1，累计到最后一个一定 ≥ 1）
                        k = N;
                    end

                    % 至少保留1个主成分
                    k = max(1, k);

                otherwise
                    error('PCAExtractor:InvalidMode', ...
                        '无效的模式 "%s"。请使用 "fixed" 或 "variance"。', mode);
            end
        end

        % -----------------------------------------------------------------
        function assertTrained(obj)
            %ASSERTTRAINED 检查模型是否已训练
            %   若未训练则抛出错误。

            if ~obj.isTrained
                error('PCAExtractor:NotTrained', ...
                    'PCA模型尚未训练。请先调用 train() 方法。');
            end
        end
    end
end
