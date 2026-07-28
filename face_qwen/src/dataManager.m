function dataset = dataManager(folderPath, seed)
% DATAMANAGER 数据管理模块：加载人脸数据集并按8:2划分训练/测试集
%
% 输入:
%   folderPath - 数据集根目录路径，每人一个子文件夹
%   seed       - (可选) 随机种子，默认42，保证可重复性
%
% 输出:
%   dataset - 结构体，包含以下字段:
%     .path           - 数据集根目录
%     .numPeople      - 总人数 (=33)
%     .imgsPerPerson  - 每人样本数 (=10)
%     .totalImages    - 总样本数 (=330)
%     .trainIdx       - 训练集 {N_train×2 cell: {图片路径, 标签}}
%     .testIdx        - 测试集 {N_test×2 cell: {图片路径, 标签}}
%     .imgSize        - 统一缩放后尺寸 [h, w] = [128, 128]
%     .classNames     - 类别名称列表 (cell array)
%
% 线性代数知识点：数据矩阵构建是PCA等算法的基础，
%   数据划分确保训练集和测试集无交集，避免数据泄漏。

    if nargin < 2
        seed = 42;
    end

    rng(seed); % 固定随机种子，确保划分可重复

    % ---- 步骤1: 遍历子文件夹，识别人员标签 ----
    % 按文件夹名作为人员标签（C-01决策）
    subdirs = dir(folderPath);
    subdirs = subdirs([subdirs.isdir]);
    subdirs = subdirs(~startsWith({subdirs.name}, '.'));

    numPeople = length(subdirs);
    classNames = cell(numPeople, 1);
    allImages  = cell(0, 2); % 存储所有图片的 {路径, 标签}
    imgCount   = zeros(numPeople, 1);

    for i = 1:numPeople
        personName = subdirs(i).name;
        classNames{i} = personName;
        personDir = fullfile(folderPath, personName);

        % 读取该人员文件夹下所有jpg图片
        imgFiles = dir(fullfile(personDir, '*.jpg'));
        if isempty(imgFiles)
            imgFiles = dir(fullfile(personDir, '*.JPG'));
        end
        if isempty(imgFiles)
            imgFiles = dir(fullfile(personDir, '*.jpeg'));
        end

        imgCount(i) = length(imgFiles);
        for j = 1:length(imgFiles)
            allImages(end+1, :) = {fullfile(personDir, imgFiles(j).name), personName};
        end
    end

    totalImages = size(allImages, 1);

    % ---- 步骤2: 按8:2比例划分训练集/测试集 ----
    % 每人独立划分，保证每人恰好8张训练、2张测试
    trainIdx = cell(0, 2);
    testIdx  = cell(0, 2);

    for i = 1:numPeople
        personName = classNames{i};
        % 找出该人员的所有图片索引
        personMask = strcmp(allImages(:, 2), personName);
        personImgIndices = find(personMask);

        % 随机打乱
        perm = randperm(length(personImgIndices));
        shuffled = personImgIndices(perm);

        % 前8张训练，后2张测试
        nTrain = round(length(shuffled) * 0.8);
        for k = 1:nTrain
            trainIdx(end+1, :) = allImages(shuffled(k), :);
        end
        for k = nTrain+1:length(shuffled)
            testIdx(end+1, :) = allImages(shuffled(k), :);
        end
    end

    % ---- 步骤3: 构建输出结构体 ----
    dataset.path           = folderPath;
    dataset.numPeople      = numPeople;
    dataset.imgsPerPerson  = totalImages / numPeople;  % 应为10
    dataset.totalImages    = totalImages;
    dataset.trainIdx       = trainIdx;
    dataset.testIdx        = testIdx;
    dataset.imgSize        = [128, 128];  % C-02决策：128×128
    dataset.classNames     = classNames;
    dataset.imgCountPerPerson = imgCount;
end
