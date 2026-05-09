function model = pca_face_recognition_course(datasetPath, faceSize, trainCountPerClass, energyThreshold, useFaceDetection, showFigures, stepByStep)
%PCA_FACE_RECOGNITION_COURSE  Extracted PCA face-recognition demo from the course slides.
%
%   model = pca_face_recognition_course()
%   model = pca_face_recognition_course(datasetPath)
%   model = pca_face_recognition_course(datasetPath, faceSize, trainCountPerClass, energyThreshold)
%
% The script scans a folder tree organized by person names:
%   datasetPath/person_1/*.jpg
%   datasetPath/person_2/*.png
%   ...
%
% It performs the classic eigenfaces workflow:
%   1. Read and preprocess face photos.
%   2. Compute the mean face.
%   3. Build the covariance matrix in sample space.
%   4. Solve for eigenfaces.
%   5. Project training and test faces into PCA space.
%   6. Classify by nearest neighbor with an optional rejection threshold.
%
% The implementation is self-contained and does not require Statistics and
% Machine Learning Toolbox. It uses the small-covariance trick from the slides.

if nargin < 1 || isempty(datasetPath)
    datasetPath = fullfile(pwd, 'face_final');
end
if nargin < 2 || isempty(faceSize)
    faceSize = [56, 46];
end
if nargin < 3 || isempty(trainCountPerClass)
    trainCountPerClass = 8;
end
if nargin < 4 || isempty(energyThreshold)
    energyThreshold = 0.90;
end
if nargin < 5 || isempty(useFaceDetection)
    useFaceDetection = true;
end
if nargin < 6 || isempty(showFigures)
    showFigures = usejava('desktop');
end
if nargin < 7 || isempty(stepByStep)
    stepByStep = false;
end

if ~isfolder(datasetPath)
    error('Dataset folder not found: %s', datasetPath);
end

classDirs = dir(datasetPath);
classDirs = classDirs([classDirs.isdir]);
classDirs = classDirs(~ismember({classDirs.name}, {'.', '..'}));
classDirs = classDirs(localSortNames({classDirs.name}));

if isempty(classDirs)
    error('No person subfolders found in: %s', datasetPath);
end

[trainImages, trainLabels, testImages, testLabels, classNames] = localLoadDataset( ...
    datasetPath, classDirs, faceSize, trainCountPerClass, useFaceDetection);

if numel(classNames) < 2
    error('Need at least 2 valid classes to train PCA.');
end
if size(trainImages, 1) < 2
    error('Not enough training images after filtering.');
end

fprintf('Classes: %d\n', numel(classNames));
fprintf('Training images: %d\n', size(trainImages, 1));
fprintf('Test images: %d\n', size(testImages, 1));

meanFace = mean(trainImages, 1);
centeredTrain = trainImages - meanFace;

% Small covariance matrix in sample space: C = A * A' / (n - 1)
sampleCov = (centeredTrain * centeredTrain.') / max(size(centeredTrain, 1) - 1, 1);
[sampleVecs, sampleVals] = eig(sampleCov, 'vector');
[sampleVals, order] = sort(sampleVals, 'descend');
sampleVecs = sampleVecs(:, order);

sampleVals(sampleVals < 0) = 0;
energy = cumsum(sampleVals) ./ max(sum(sampleVals), eps);
k = find(energy >= energyThreshold, 1, 'first');
if isempty(k)
    k = size(sampleVecs, 2);
end
k = max(1, min(k, size(sampleVecs, 2)));

eigenfaces = centeredTrain.' * sampleVecs(:, 1:k);
eigenfaces = localNormalizeColumns(eigenfaces);

trainProj = centeredTrain * eigenfaces;
testProj = [];
if ~isempty(testImages)
    centeredTest = testImages - meanFace;
    testProj = centeredTest * eigenfaces;
end

threshold = localEstimateThreshold(trainProj);

if ~isempty(testProj)
    [predLabels, minDistances, nearestTrainIdx] = localNearestNeighborClassify(testProj, trainProj, trainLabels, threshold);
    accuracy = mean(predLabels(:) == testLabels(:));
else
    predLabels = [];
    minDistances = [];
    nearestTrainIdx = [];
    accuracy = NaN;
end

model = struct();
model.method = 'eigenfaces-pca-nearest-neighbor';
model.datasetPath = datasetPath;
model.faceSize = faceSize;
model.classNames = classNames;
model.meanFace = meanFace;
model.eigenfaces = eigenfaces;
model.sampleEigenvalues = sampleVals;
model.cumulativeEnergy = energy;
model.trainProjection = trainProj;
model.trainLabels = trainLabels;
model.testProjection = testProj;
model.testLabels = testLabels;
model.predictedLabels = predLabels;
model.minDistances = minDistances;
model.nearestTrainIdx = nearestTrainIdx;
model.threshold = threshold;
model.energyThreshold = energyThreshold;
model.selectedComponents = k;
model.testAccuracy = accuracy;

save(fullfile(pwd, 'pcaFaceModel.mat'), 'model');
fprintf('Selected components: %d\n', k);
fprintf('Threshold: %.4f\n', threshold);
if ~isnan(accuracy)
    fprintf('Test accuracy: %.2f%%\n', accuracy * 100);
end
fprintf('Model saved to: %s\n', fullfile(pwd, 'pcaFaceModel.mat'));

if stepByStep
    localShowManualReport(classNames, trainLabels, testLabels, trainProj, testProj, predLabels, minDistances, nearestTrainIdx, threshold, k, energy);
elseif showFigures
    localShowModel(meanFace, eigenfaces, faceSize, classNames, trainProj, trainLabels, testProj, testLabels, predLabels, sampleVals, energy, centeredTrain);
end

end

function [trainImages, trainLabels, testImages, testLabels, classNames] = localLoadDataset(datasetPath, classDirs, faceSize, trainCountPerClass, useFaceDetection)
trainImages = [];
trainLabels = [];
testImages = [];
testLabels = [];
classNames = {};

faceDetector = [];
if useFaceDetection
    try
        faceDetector = vision.CascadeObjectDetector('FrontalFaceCART', 'MergeThreshold', 4, 'MinSize', [40 40]);
    catch
        faceDetector = [];
    end
end

for ci = 1:numel(classDirs)
    className = classDirs(ci).name;
    classPath = fullfile(datasetPath, className);
    imageFiles = localListImages(classPath);
    if numel(imageFiles) < 2
        continue;
    end

    classNames{end + 1} = className; %#ok<AGROW>
    classIdx = numel(classNames);

    rng(classIdx + 42);
    order = randperm(numel(imageFiles));
    nTrain = min(trainCountPerClass, numel(imageFiles) - 1);
    trainIdx = order(1:nTrain);
    testIdx = order(nTrain + 1:end);

    for i = 1:numel(trainIdx)
        imgPath = fullfile(classPath, imageFiles(trainIdx(i)).name);
        rawImage = imread(imgPath);
        processed = localPrepareFace(rawImage, faceSize, faceDetector);
        trainImages = [trainImages; processed(:).']; %#ok<AGROW>
        trainLabels = [trainLabels; classIdx]; %#ok<AGROW>
    end

    for i = 1:numel(testIdx)
        imgPath = fullfile(classPath, imageFiles(testIdx(i)).name);
        rawImage = imread(imgPath);
        processed = localPrepareFace(rawImage, faceSize, faceDetector);
        testImages = [testImages; processed(:).']; %#ok<AGROW>
        testLabels = [testLabels; classIdx]; %#ok<AGROW>
    end
end

if isempty(classNames)
    error('No usable image folders found under: %s', datasetPath);
end

end

function imageFiles = localListImages(classPath)
patterns = {'*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif', '*.tiff', '*.JPG', '*.JPEG', '*.PNG', '*.BMP', '*.TIF', '*.TIFF'};
imageFiles = struct('name', {}, 'folder', {}, 'date', {}, 'bytes', {}, 'isdir', {}, 'datenum', {});
for i = 1:numel(patterns)
    imageFiles = [imageFiles; dir(fullfile(classPath, patterns{i}))]; %#ok<AGROW>
end
if isempty(imageFiles)
    return;
end
names = {imageFiles.name};
[~, order] = sort(lower(names));
imageFiles = imageFiles(order);
end

function face = localPrepareFace(rawImage, faceSize, faceDetector)
if ndims(rawImage) == 3
    gray = rgb2gray(rawImage);
else
    gray = rawImage;
end
gray = im2double(gray);

if ~isempty(faceDetector)
    try
        boxes = faceDetector(gray);
    catch
        boxes = [];
    end
    if ~isempty(boxes)
        area = boxes(:, 3) .* boxes(:, 4);
        [~, idx] = max(area);
        gray = imcrop(gray, boxes(idx, :));
    else
        gray = localCenterCrop(gray);
    end
else
    gray = localCenterCrop(gray);
end

gray = imresize(gray, faceSize);
gray = adapthisteq(gray);
face = gray;
end

function cropped = localCenterCrop(image)
[h, w] = size(image);
s = min(h, w);
row0 = floor((h - s) / 2) + 1;
col0 = floor((w - s) / 2) + 1;
cropped = image(row0:row0 + s - 1, col0:col0 + s - 1);
end

function normalized = localNormalizeColumns(matrix)
normalized = matrix;
for i = 1:size(matrix, 2)
    col = matrix(:, i);
    nrm = norm(col);
    if nrm > eps
        normalized(:, i) = col / nrm;
    end
end
end

function threshold = localEstimateThreshold(trainProj)
if size(trainProj, 1) < 2
    threshold = inf;
    return;
end

maxDistance = 0;
for i = 1:size(trainProj, 1) - 1
    ref = trainProj(i, :);
    for j = i + 1:size(trainProj, 1)
        dist = norm(ref - trainProj(j, :));
        if dist > maxDistance
            maxDistance = dist;
        end
    end
end

threshold = 0.5 * maxDistance;
end

function [predLabels, minDistances, nearestTrainIdx] = localNearestNeighborClassify(testProj, trainProj, trainLabels, threshold)
predLabels = zeros(size(testProj, 1), 1);
minDistances = zeros(size(testProj, 1), 1);
nearestTrainIdx = zeros(size(testProj, 1), 1);

for i = 1:size(testProj, 1)
    distances = sqrt(sum((trainProj - testProj(i, :)).^2, 2));
    [minDistances(i), idx] = min(distances);
    nearestTrainIdx(i) = idx;
    if minDistances(i) <= threshold
        predLabels(i) = trainLabels(idx);
    else
        predLabels(i) = 0;
    end
end
end

function localShowModel(meanFace, eigenfaces, faceSize, classNames, trainProj, trainLabels, testProj, testLabels, predLabels, sampleVals, energy, centeredTrain)
figure('Name', 'PCA Face Model', 'NumberTitle', 'off', 'Color', 'w');
tiledlayout(2, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
imshow(reshape(meanFace, faceSize), []);
title('Mean Face');

nexttile;
numShow = min(6, size(eigenfaces, 2));
montageImages = zeros(faceSize(1), faceSize(2), 1, numShow);
for i = 1:numShow
    montageImages(:, :, 1, i) = reshape(eigenfaces(:, i), faceSize);
end
montage(montageImages, 'Size', [2, 3]);
title('Top Eigenfaces');

nexttile;
plot(1:numel(sampleVals), energy, 'LineWidth', 1.6);
grid on;
xlabel('Component');
ylabel('Cumulative energy');
title('Variance Retention');
ylim([0, 1]);

nexttile;
if size(trainProj, 2) >= 2
    scatter(trainProj(:, 1), trainProj(:, 2), 24, trainLabels, 'filled');
    xlabel('PC1');
    ylabel('PC2');
else
    scatter(trainProj(:, 1), zeros(size(trainProj, 1), 1), 24, trainLabels, 'filled');
    xlabel('PC1');
end
grid on;
title('Train Projection');

nexttile;
if ~isempty(testProj)
    if size(testProj, 2) >= 2
        scatter(testProj(:, 1), testProj(:, 2), 24, testLabels, 'filled');
        xlabel('PC1');
        ylabel('PC2');
    else
        scatter(testProj(:, 1), zeros(size(testProj, 1), 1), 24, testLabels, 'filled');
        xlabel('PC1');
    end
    grid on;
    title('Test Projection');
else
    axis off;
end

nexttile;
axis off;
if ~isempty(predLabels)
    acc = mean(predLabels(:) == testLabels(:));
    reconIdx = 1;
    original = centeredTrain(reconIdx, :) + meanFace;
    projected = centeredTrain(reconIdx, :) * eigenfaces;
    recon = meanFace + projected * eigenfaces.';
    origImg = reshape(original, faceSize);
    reconImg = reshape(recon, faceSize);
    diffImg = abs(origImg - reconImg);

    text(0.02, 0.90, sprintf('Classes: %d', numel(classNames)), 'FontSize', 11);
    text(0.02, 0.72, sprintf('Accuracy: %.2f%%', acc * 100), 'FontSize', 11);
    text(0.02, 0.54, sprintf('Components: %d', size(eigenfaces, 2)), 'FontSize', 11);
    text(0.02, 0.36, sprintf('Samples shown: %d train / %d test', size(trainProj, 1), size(testProj, 1)), 'FontSize', 11);

    ax1 = axes('Position', [0.60 0.58 0.16 0.16]);
    imshow(origImg, []);
    title(ax1, 'Original');
    ax2 = axes('Position', [0.79 0.58 0.16 0.16]);
    imshow(reconImg, []);
    title(ax2, 'Reconstructed');
    ax3 = axes('Position', [0.70 0.28 0.16 0.16]);
    imshow(diffImg, []);
    title(ax3, 'Abs Error');
else
    text(0.02, 0.5, 'No test samples found.', 'FontSize', 11);
end

text(0.02, 0.08, 'Run pca_face_recognition_course([], [], [], [], [], true) to see the full PCA pipeline.', 'FontSize', 9);
end

function localShowManualReport(classNames, trainLabels, testLabels, trainProj, testProj, predLabels, minDistances, nearestTrainIdx, threshold, selectedComponents, energy)
fprintf('\n====== PCA 手动报告 ======\n');
fprintf('保留主成分数: %d\n', selectedComponents);
fprintf('阈值: %.4f\n', threshold);
fprintf('累计能量: %.2f%%\n', 100 * energy(selectedComponents));

for ci = 1:numel(classNames)
    fprintf('\n--- %s ---\n', classNames{ci});
    trainIdx = find(trainLabels == ci);
    testIdx = find(testLabels == ci);

    if ~isempty(trainIdx)
        classMean = mean(trainProj(trainIdx, :), 1);
        fprintf('训练样本数: %d\n', numel(trainIdx));
        fprintf('该人的训练集 PCA 均值: %s\n', localFormatVector(classMean));
        firstTrainIdx = trainIdx(1);
        fprintf('第 1 个训练样本 PCA: %s\n', localFormatVector(trainProj(firstTrainIdx, :)));
    else
        fprintf('训练样本数: 0\n');
    end

    if isempty(testIdx)
        fprintf('测试样本数: 0\n');
        continue;
    end

    fprintf('测试样本数: %d\n', numel(testIdx));
    for i = 1:numel(testIdx)
        idx = testIdx(i);
        actualName = classNames{testLabels(idx)};
        if predLabels(idx) == 0
            predName = '未知';
        else
            predName = classNames{predLabels(idx)};
        end
        fprintf('  样本 %d PCA: %s\n', i, localFormatVector(testProj(idx, :)));
        fprintf('  识别结果: %s -> %s, 距离 %.4f, 最近训练样本 #%d\n', actualName, predName, minDistances(idx), nearestTrainIdx(idx));
    end

    if ci < numel(classNames)
        localPauseForEnter(sprintf('按 Enter 查看下一位：%s', classNames{ci + 1}));
    end
end

if ~isempty(predLabels)
    acc = mean(predLabels(:) == testLabels(:));
    fprintf('\n总体准确率: %.2f%%\n', acc * 100);
else
    fprintf('\n没有测试样本，无法计算准确率。\n');
end
fprintf('========================\n');
end

function localPauseForEnter(promptText)
if usejava('desktop')
    try
        input(sprintf('%s\n', promptText), 's');
    catch
    end
else
    fprintf('%s\n', promptText);
end
end

function text = localFormatVector(values)
showCount = min(5, numel(values));
parts = strings(1, showCount);
for i = 1:showCount
    parts(i) = sprintf('%.3f', values(i));
end
if numel(values) > showCount
    text = sprintf('[%s, ...]', strjoin(parts, ', '));
else
    text = sprintf('[%s]', strjoin(parts, ', '));
end
end

function order = localSortNames(names)
tokens = regexp(names, '\\d+', 'match');
keys = zeros(numel(names), 1);
for i = 1:numel(names)
    if isempty(tokens{i})
        keys(i) = inf;
    else
        keys(i) = str2double(tokens{i}{end});
        if isnan(keys(i))
            keys(i) = inf;
        end
    end
end
[~, order] = sortrows([keys, (1:numel(names)).']);
order = order(:).';
end