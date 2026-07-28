classdef DataManager < handle
    % DataManager  人脸识别数据集管理类 (handle 子类)
    % 管理 33 人 × 10 张 = 330 张图片的人脸数据集，支持 8:2 分层划分。
    %
    % 属性:
    %   datasetPath  - 数据集根目录路径
    %   imagePaths   - 所有图片的完整路径 (cell array)
    %   labels       - 每张图片对应的人名 (cell array)
    %   trainIdx     - 训练集索引 (逻辑值或数值)
    %   testIdx      - 测试集索引 (逻辑值或数值)
    %   numPeople    - 人数 (固定 33)
    %   imgSize      - 图像尺寸 [高度, 宽度]
    %
    % 方法:
    %   importDataset - 扫描文件夹导入数据集
    %   splitDataset  - 执行分层 8:2 划分
    %   getStatistics - 返回数据集统计信息结构体
    %   getImagePaths - 返回所有图片路径
    %   getTrainTestSets - 返回训练/测试集路径与标签
    %   previewImages - 返回指定人的前 N 张图片数据
    %   exportSplit   - 保存划分结果到 .mat 文件
    %   loadSplit     - 从 .mat 文件加载划分结果

    properties
        datasetPath (1,1) string = ""     % 数据集根目录
        imagePaths  cell                  % 所有图片路径 {N×1}
        labels      cell                  % 对应标签 {N×1}
        trainIdx                         % 训练集索引 (logical 或 double)
        testIdx                          % 测试集索引 (logical 或 double)
        numPeople   (1,1) double = 33    % 人数
        imgSize     (1,2) double = [0, 0]  % [高度, 宽度]
    end

    properties (Access = private)
        loadedFromFile (1,1) logical = false  % 标记是否从文件加载
    end

    % ------------------------------------------------------------------ %
    % 公开方法
    % ------------------------------------------------------------------ %
    methods

        function obj = DataManager(folderPath)
            % DataManager 构造函数
            %   输入: folderPath (可选) - 数据集根目录，提供则立即导入
            %
            %   示例:
            %       dm = DataManager('d:\dataset\faces');
            %       dm = DataManager();  % 之后调用 importDataset

            if nargin >= 1 && ~isempty(folderPath)
                obj.importDataset(folderPath);
            end
        end

        % ------------------------------------------------------------------ %
        function importDataset(obj, folderPath)
            % importDataset  扫描文件夹并导入数据集
            %   输入: folderPath - 数据集根目录 (string 或 char)
            %
            %   目录结构要求:
            %       root/
            %         person1/  (内含 10 张 .jpg)
            %         person2/
            %         ...
            %         person33/
            %
            %   抛出: 目录不存在、非目录、图片格式错误时抛出异常

            % ---- 参数校验 ----
            arguments
                obj
                folderPath (1,:) {mustBeText, mustBeNonempty}
            end

            folderStr = char(folderPath);

            % 检查路径是否存在且为目录
            if ~exist(folderStr, 'dir')
                error('DataManager:DirNotFound', ...
                    '数据集目录不存在: %s', folderStr);
            end

            obj.datasetPath = string(folderStr);

            % ---- 扫描子目录 ----
            subDirs = dir(folderStr);
            % 过滤出目录 (排除 . 和 ..)
            subDirs = subDirs([subDirs.isdir]);
            subDirs = subDirs(~ismember({subDirs.name}, {'.', '..'}));

            % 按名称排序，保证稳定顺序
            [~, sortIdx] = sort({subDirs.name});
            subDirs = subDirs(sortIdx);

            if isempty(subDirs)
                error('DataManager:NoSubdirs', ...
                    '目录 "%s" 下未找到任何子文件夹', folderStr);
            end

            % ---- 遍历子目录收集图片 ----
            allPaths = {};
            allLabels = {};

            % 支持的图片扩展名 (小写)
            validExts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'};

            for i = 1:length(subDirs)
                personName = subDirs(i).name;
                personDir  = fullfile(folderStr, personName);

                % 获取该目录下所有文件
                files = dir(personDir);
                files = files(~[files.isdir]);  % 排除子目录

                % 筛选图片文件 (不区分大小写)
                imgFiles = files(...
                    ismember(lower(extractFileExt({files.name})), validExts));

                if isempty(imgFiles)
                    warning('DataManager:NoImagesInDir', ...
                        '目录 "%s" 中未找到图片文件, 已跳过', personDir);
                    continue;
                end

                % 按文件名排序保证顺序
                [~, fIdx] = sort({imgFiles.name});
                imgFiles = imgFiles(fIdx);

                for j = 1:length(imgFiles)
                    fullPath = fullfile(personDir, imgFiles(j).name);
                    allPaths{end+1, 1} = fullPath;   %#ok<AGROW>
                    allLabels{end+1, 1} = personName; %#ok<AGROW>
                end
            end

            if isempty(allPaths)
                error('DataManager:NoImagesFound', ...
                    '未在 "%s" 下找到任何图片文件', folderStr);
            end

            obj.imagePaths = allPaths;
            obj.labels     = allLabels;

            % ---- 读取第一张图获取尺寸 ----
            try
                info = imfinfo(allPaths{1});
                obj.imgSize = [info.Height, info.Width];
            catch ME
                warning('DataManager:ReadSizeFail', ...
                    '无法读取图片尺寸: %s', ME.message);
                obj.imgSize = [0, 0];
            end

            % 重置划分状态
            obj.trainIdx = [];
            obj.testIdx  = [];
            obj.loadedFromFile = false;

            % 输出摘要
            uniqueLabels = unique(allLabels, 'stable');
            fprintf('[DataManager] 导入完成: %d 张图片, %d 人\n', ...
                length(allPaths), length(uniqueLabels));
        end

        % ------------------------------------------------------------------ %
        function splitDataset(obj, trainPerPerson)
            % splitDataset  执行分层 8:2 训练/测试集划分
            %   输入: trainPerPerson (可选) - 每人训练样本数, 默认 8
            %
            %   每人必须有至少 trainPerPerson + 1 张图片, 否则报错。
            %   划分结果存储在 trainIdx / testIdx 中 (logical 向量)。

            arguments
                obj
                trainPerPerson (1,1) double {mustBePositive, mustBeInteger} = 8
            end

            % 确保数据集已导入
            obj.assertImported();

            % 获取所有人名 (保持稳定顺序)
            allLabels = obj.labels;
            uniqueLabels = unique(allLabels, 'stable');
            nPeople = length(uniqueLabels);

            obj.numPeople = nPeople;

            % 初始化索引
            nTotal = length(allLabels);
            trainLogical = false(nTotal, 1);
            testLogical  = false(nTotal, 1);

            % ---- 逐人分层抽样 ----
            for i = 1:nPeople
                person = uniqueLabels{i};
                personMask = strcmp(allLabels, person);
                personIndices = find(personMask);
                nPersonTotal = length(personIndices);

                % 校验数量
                if nPersonTotal < trainPerPerson + 1
                    error('DataManager:InsufficientSamples', ...
                        '%s 只有 %d 张图片, 需要至少 %d 张才能划分', ...
                        person, nPersonTotal, trainPerPerson + 1);
                end

                % 随机打乱索引 (每次结果不同, 如需复现可外部设置 rng)
                shuffled = personIndices(randperm(nPersonTotal));

                % 前 trainPerPerson 张作训练, 其余作测试
                trainIdxPerson = shuffled(1:trainPerPerson);
                testIdxPerson  = shuffled(trainPerPerson+1:end);

                trainLogical(trainIdxPerson) = true;
                testLogical(testIdxPerson)   = true;
            end

            obj.trainIdx = trainLogical;
            obj.testIdx  = testLogical;
            obj.loadedFromFile = false;

            % 输出划分摘要
            nTrain = sum(trainLogical);
            nTest  = sum(testLogical);
            fprintf('[DataManager] 划分完成: 训练 %d 张, 测试 %d 张 (%.1f%% / %.1f%%)\n', ...
                nTrain, nTest, 100*nTrain/nTotal, 100*nTest/nTotal);
        end

        % ------------------------------------------------------------------ %
        function stats = getStatistics(obj)
            % getStatistics  返回数据集统计信息结构体
            %
            %   返回字段:
            %       totalImages  - 图片总数
            %       numPeople    - 人数
            %       imgSize      - 图片尺寸 [h, w]
            %       imagesPerPerson - 每人图片数的结构体数组
            %       trainCount   - 训练集数量 (若已划分)
            %       testCount    - 测试集数量 (若已划分)
            %       splitRatio   - 划分比例 (若已划分)

            obj.assertImported();

            % 基础统计
            stats.totalImages = length(obj.imagePaths);
            stats.numPeople   = obj.numPeople;
            stats.imgSize     = obj.imgSize;

            % 每人图片数
            uniqueLabels = unique(obj.labels, 'stable');
            personInfo = struct('name', {}, 'count', {});
            for i = 1:length(uniqueLabels)
                personInfo(i).name  = uniqueLabels{i};
                personInfo(i).count = sum(strcmp(obj.labels, uniqueLabels{i}));
            end
            stats.imagesPerPerson = personInfo;

            % 划分统计 (如果已划分)
            if ~isempty(obj.trainIdx) && ~isempty(obj.testIdx)
                stats.trainCount  = sum(obj.trainIdx);
                stats.testCount   = sum(obj.testIdx);
                stats.splitRatio  = stats.trainCount / (stats.trainCount + stats.testCount);
            else
                stats.trainCount  = [];
                stats.testCount   = [];
                stats.splitRatio  = [];
            end
        end

        % ------------------------------------------------------------------ %
        function paths = getImagePaths(obj)
            % getImagePaths  返回所有图片路径的 cell array
            paths = obj.imagePaths;
        end

        % ------------------------------------------------------------------ %
        function [trainPaths, trainLabels, testPaths, testLabels] = getTrainTestSets(obj)
            % getTrainTestSets  返回训练集和测试集的路径与标签
            %
            %   输出:
            %       trainPaths  - 训练集图片路径 (cell)
            %       trainLabels - 训练集标签 (cell)
            %       testPaths   - 测试集图片路径 (cell)
            %       testLabels  - 测试集标签 (cell)
            %
            %   必须先调用 splitDataset, 否则报错。

            obj.assertImported();

            if isempty(obj.trainIdx) || isempty(obj.testIdx)
                error('DataManager:SplitNotPerformed', ...
                    '请先调用 splitDataset() 进行数据集划分');
            end

            trainPaths  = obj.imagePaths(obj.trainIdx);
            trainLabels = obj.labels(obj.trainIdx);
            testPaths   = obj.imagePaths(obj.testIdx);
            testLabels  = obj.labels(obj.testIdx);
        end

        % ------------------------------------------------------------------ %
        function imgData = previewImages(obj, personIdx, numImages)
            % previewImages  返回指定人的前 N 张图片数据，用于预览
            %
            %   输入:
            %       personIdx - 人员序号 (1 ~ numPeople)
            %       numImages - 要返回的图片数量 (默认 3)
            %
            %   输出:
            %       imgData - 结构体数组, 含字段: path, data, label
            %                  data 为灰度或 RGB 矩阵
            %
            %   抛出: personIdx 越界、图片无法读取时抛出异常

            arguments
                obj
                personIdx (1,1) double {mustBePositive, mustBeInteger}
                numImages (1,1) double {mustBePositive, mustBeInteger} = 3
            end

            obj.assertImported();

            % 获取所有人名
            uniqueLabels = unique(obj.labels, 'stable');

            if personIdx > length(uniqueLabels)
                error('DataManager:PersonIdxOutOfRange', ...
                    'personIdx=%d 超出范围 (1 ~ %d)', personIdx, length(uniqueLabels));
            end

            targetPerson = uniqueLabels{personIdx};
            personMask   = strcmp(obj.labels, targetPerson);
            personPaths  = obj.imagePaths(personMask);

            % 限制返回数量
            nReturn = min(numImages, length(personPaths));

            imgData = struct('path', {}, 'data', {}, 'label', {});
            for i = 1:nReturn
                try
                    imgData(i).path  = personPaths{i};
                    imgData(i).data  = imread(personPaths{i});
                    imgData(i).label = targetPerson;
                catch ME
                    warning('DataManager:PreviewReadFail', ...
                        '无法读取图片 "%s": %s', personPaths{i}, ME.message);
                    imgData(i).path  = personPaths{i};
                    imgData(i).data  = [];
                    imgData(i).label = targetPerson;
                end
            end
        end

        % ------------------------------------------------------------------ %
        function exportSplit(obj, savePath)
            % exportSplit  将训练/测试集索引保存到 .mat 文件
            %
            %   输入: savePath - .mat 文件保存路径
            %
            %   保存变量:
            %       trainIdx    - 训练集索引 (logical)
            %       testIdx     - 测试集索引 (logical)
            %       imagePaths  - 全部图片路径
            %       labels      - 全部标签
            %       imgSize     - 图片尺寸
            %       numPeople   - 人数
            %       exportTime  - 导出时间戳

            arguments
                obj
                savePath (1,:) {mustBeText, mustBeNonempty}
            end

            obj.assertImported();

            if isempty(obj.trainIdx) || isempty(obj.testIdx)
                error('DataManager:SplitNotPerformed', ...
                    '请先调用 splitDataset() 再进行导出');
            end

            % 检查目录是否存在，不存在则创建
            saveDir = fileparts(char(savePath));
            if ~isempty(saveDir) && ~exist(saveDir, 'dir')
                mkdir(saveDir);
            end

            trainIdx   = obj.trainIdx;
            testIdx    = obj.testIdx;
            imagePaths = obj.imagePaths;
            labels     = obj.labels;
            imgSize    = obj.imgSize;
            numPeople  = obj.numPeople;
            exportTime = datetime('now');

            try
                save(char(savePath), 'trainIdx', 'testIdx', 'imagePaths', ...
                    'labels', 'imgSize', 'numPeople', 'exportTime', '-v7.3');
                fprintf('[DataManager] 划分结果已保存至: %s\n', savePath);
            catch ME
                error('DataManager:ExportFailed', ...
                    '导出失败: %s', ME.message);
            end
        end

        % ------------------------------------------------------------------ %
        function loadSplit(obj, loadPath)
            % loadSplit  从 .mat 文件加载已保存的划分结果
            %
            %   输入: loadPath - .mat 文件路径
            %
            %   注意: 加载后 imagePaths / labels 会被替换为文件中保存的值。
            %         同时恢复 trainIdx / testIdx 等状态。

            arguments
                obj
                loadPath (1,:) {mustBeText, mustBeNonempty}
            end

            loadStr = char(loadPath);
            if ~exist(loadStr, 'file')
                error('DataManager:FileNotFound', ...
                    '未找到划分文件: %s', loadStr);
            end

            try
                S = load(loadStr, 'trainIdx', 'testIdx', 'imagePaths', ...
                    'labels', 'imgSize', 'numPeople');
            catch ME
                error('DataManager:LoadFailed', ...
                    '加载文件失败: %s', ME.message);
            end

            % 检查必要字段
            requiredFields = {'trainIdx', 'testIdx', 'imagePaths', 'labels'};
            missingFields = requiredFields(~isfield(S, requiredFields));
            if ~isempty(missingFields)
                error('DataManager:MissingFields', ...
                    '文件中缺少必要字段: %s', strjoin(missingFields, ', '));
            end

            % 赋值到对象属性
            obj.trainIdx     = S.trainIdx;
            obj.testIdx      = S.testIdx;
            obj.imagePaths   = S.imagePaths;
            obj.labels       = S.labels;

            if isfield(S, 'imgSize')
                obj.imgSize = S.imgSize;
            end
            if isfield(S, 'numPeople')
                obj.numPeople = S.numPeople;
            end

            obj.loadedFromFile = true;

            nTrain = sum(S.trainIdx);
            nTest  = sum(S.testIdx);
            fprintf('[DataManager] 划分已从 "%s" 加载: 训练 %d, 测试 %d\n', ...
                loadStr, nTrain, nTest);
        end
    end

    % ------------------------------------------------------------------ %
    % 私有方法
    % ------------------------------------------------------------------ %
    methods (Access = private)

        function assertImported(obj)
            % assertImported  检查数据集是否已导入，未导入则报错
            if isempty(obj.imagePaths)
                error('DataManager:NotImported', ...
                    '数据集尚未导入, 请先调用 importDataset()');
            end
        end
    end
end

% ========================================================================== %
% 局部函数
% ========================================================================== %

function ext = extractFileExt(fileNames)
    % extractFileExt  提取文件名列表的扩展名 (小写)
    %   输入: fileNames - 文件名 cell array
    %   输出: ext       - 扩展名 cell array (包含 '.')
    n = length(fileNames);
    ext = cell(n, 1);
    for i = 1:n
        [~, ~, e] = fileparts(fileNames{i});
        ext{i} = lower(e);
    end
end
