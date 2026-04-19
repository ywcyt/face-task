%% Closed-set face recognition training (HOG + weighted kNN)
% Target: recognize only people in face_labeled.

clear; clc; close all;
rng(42);

%% Configuration
datasetPath = fullfile(pwd, 'face_labeled');
modelSavePath = fullfile(pwd, 'trainedFaceNet.mat');
faceSize = [160, 128];
imagesPerPerson = 10;
trainPerPerson = 9;
kNeighbors = 5;
augmentRounds = 6;   % 每张训练图额外随机增强次数
showProgress = true; % 显示实时进度条

if ~isfolder(datasetPath)
    error('Dataset folder not found: %s', datasetPath);
end
if trainPerPerson <= 0 || trainPerPerson >= imagesPerPerson
    error('trainPerPerson must be in (0, imagesPerPerson).');
end

detectorCART = vision.CascadeObjectDetector('FrontalFaceCART', ...
    'MergeThreshold', 4, 'MinSize', [60 60]);
detectorLBP = vision.CascadeObjectDetector('FrontalFaceLBP', ...
    'MergeThreshold', 5, 'MinSize', [60 60]);

%% Read labeled folders
classDirs = dir(datasetPath);
classDirs = classDirs([classDirs.isdir]);
classDirs = classDirs(~ismember({classDirs.name}, {'.', '..'}));
classDirs = classDirs(localSortName({classDirs.name}));

if numel(classDirs) < 2
    error('Need at least 2 person folders in: %s', datasetPath);
end

Xtrain = [];
Ytrain = [];
Xtest = [];
Ytest = [];
classNames = {};

% 预先统计总处理量，供实时进度显示。
totalOps = 0;
for ci = 1:numel(classDirs)
    classPath = fullfile(datasetPath, classDirs(ci).name);
    files = [dir(fullfile(classPath, '*.jpg')); ...
             dir(fullfile(classPath, '*.jpeg')); ...
             dir(fullfile(classPath, '*.png')); ...
             dir(fullfile(classPath, '*.bmp'))];
    if numel(files) < 2
        continue;
    end
    nTrain = min(trainPerPerson, numel(files)-1);
    nTest = numel(files) - nTrain;
    totalOps = totalOps + nTrain * (1 + 3 + augmentRounds) + nTest;
end

opCount = 0;
if showProgress
    hwb = waitbar(0, 'Preparing training data...');
end

for ci = 1:numel(classDirs)
    className = classDirs(ci).name;
    classPath = fullfile(datasetPath, className);
    files = [dir(fullfile(classPath, '*.jpg')); ...
             dir(fullfile(classPath, '*.jpeg')); ...
             dir(fullfile(classPath, '*.png')); ...
             dir(fullfile(classPath, '*.bmp'))];

    if isempty(files)
        continue;
    end

    files = localSortFilesByNumericName(files);
    if numel(files) < 2
        continue;
    end

    classNames{end+1} = className; %#ok<AGROW>
    classIdx = numel(classNames);

    if numel(files) ~= imagesPerPerson
        warning('Folder %s has %d images (expected %d).', className, numel(files), imagesPerPerson);
    end

    idx = randperm(numel(files));
    nTrain = min(trainPerPerson, numel(files)-1);
    trainIdx = idx(1:nTrain);
    testIdx = idx(nTrain+1:end);

    for i = 1:numel(trainIdx)
        I = imread(fullfile(classPath, files(trainIdx(i)).name));
        Iproc = localPrepareFace(I, faceSize, detectorCART, detectorLBP);

        feat = localExtractFeature(Iproc);
        Xtrain = [Xtrain; feat]; %#ok<AGROW>
        Ytrain = [Ytrain; classIdx]; %#ok<AGROW>
        opCount = opCount + 1;
        localUpdateProgress(showProgress, hwb, opCount, totalOps, 'Building train set');

        % Lightweight augmentation improves robustness for webcam lighting.
        Iflip = fliplr(Iproc);
        Xtrain = [Xtrain; localExtractFeature(Iflip)]; %#ok<AGROW>
        Ytrain = [Ytrain; classIdx]; %#ok<AGROW>
        opCount = opCount + 1;
        localUpdateProgress(showProgress, hwb, opCount, totalOps, 'Building train set');

        Idark = imadjust(Iproc, [], [], 0.85);
        Ibright = imadjust(Iproc, [], [], 1.15);
        Xtrain = [Xtrain; localExtractFeature(Idark); localExtractFeature(Ibright)]; %#ok<AGROW>
        Ytrain = [Ytrain; classIdx; classIdx]; %#ok<AGROW>
        opCount = opCount + 2;
        localUpdateProgress(showProgress, hwb, opCount, totalOps, 'Building train set');

        % Random perturbation rounds for larger training volume.
        for ar = 1:augmentRounds
            Iaug = localRandomAugment(Iproc);
            Xtrain = [Xtrain; localExtractFeature(Iaug)]; %#ok<AGROW>
            Ytrain = [Ytrain; classIdx]; %#ok<AGROW>
            opCount = opCount + 1;
            localUpdateProgress(showProgress, hwb, opCount, totalOps, ...
                sprintf('Augmenting data (%d/%d)', ar, augmentRounds));
        end
    end

    for i = 1:numel(testIdx)
        I = imread(fullfile(classPath, files(testIdx(i)).name));
        Iproc = localPrepareFace(I, faceSize, detectorCART, detectorLBP);
        Xtest = [Xtest; localExtractFeature(Iproc)]; %#ok<AGROW>
        Ytest = [Ytest; classIdx]; %#ok<AGROW>
        opCount = opCount + 1;
        localUpdateProgress(showProgress, hwb, opCount, totalOps, 'Building test set');
    end
end

if showProgress && ishandle(hwb)
    close(hwb);
end

numClasses = numel(classNames);
if numClasses < 2
    error('Not enough valid classes in face_labeled.');
end

fprintf('Training samples: %d, Test samples: %d, Classes: %d\n', size(Xtrain, 1), size(Xtest, 1), numClasses);
fprintf('Augmentation rounds per train image: %d\n', augmentRounds);

%% Feature normalization
featMu = mean(Xtrain, 1);
featSigma = std(Xtrain, 0, 1);
featSigma(featSigma < 1e-6) = 1;

XtrainN = bsxfun(@rdivide, bsxfun(@minus, Xtrain, featMu), featSigma);
XtestN = bsxfun(@rdivide, bsxfun(@minus, Xtest, featMu), featSigma);

%% Evaluate closed-set classifier
pred = zeros(size(Ytest));
conf = zeros(size(Ytest));
for i = 1:size(XtestN, 1)
    [pred(i), conf(i)] = localPredictWeightedKNN(XtestN(i, :), XtrainN, Ytrain, numClasses, kNeighbors);
end

accuracy = mean(pred == Ytest);
fprintf('Closed-set accuracy: %.2f%%\n', accuracy * 100);

figure('Name', 'Confusion Matrix');
confusionchart(categorical(classNames(Ytest)), categorical(classNames(pred)));

%% Save model
model = struct();
model.method = 'hog-weighted-knn-closedset';
model.faceSize = faceSize;
model.classNames = classNames;
model.kNeighbors = kNeighbors;
model.featMu = featMu;
model.featSigma = featSigma;
model.trainFeature = XtrainN;
model.trainLabel = Ytrain;
model.testAccuracy = accuracy;

save(modelSavePath, 'model');
fprintf('Model saved to: %s\n', modelSavePath);

release(detectorCART);
release(detectorLBP);

function Iout = localPrepareFace(I, faceSize, detectorCART, detectorLBP)
if size(I, 3) == 3
    G = rgb2gray(I);
else
    G = I;
end

bboxes = detectorCART(G);
if isempty(bboxes)
    bboxes = detectorLBP(G);
end

if ~isempty(bboxes)
    [~, idx] = max(bboxes(:,3) .* bboxes(:,4));
    G = imcrop(G, bboxes(idx, :));
else
    G = localCenterCrop(G);
end

G = im2single(imresize(G, faceSize));
Iout = adapthisteq(G);
end

function feat = localExtractFeature(I)
feat = extractHOGFeatures(I, 'CellSize', [8 8], 'BlockSize', [2 2], 'NumBins', 9);
end

function Iaug = localRandomAugment(I)
ang = -10 + 20 * rand();
tx = -6 + 12 * rand();
ty = -6 + 12 * rand();
scale = 0.92 + 0.16 * rand();
tform = affine2d([scale*cosd(ang) sind(ang) 0; -sind(ang) scale*cosd(ang) 0; tx ty 1]);
R = imref2d(size(I));
J = imwarp(I, tform, 'OutputView', R, 'FillValues', 0);

gamma = 0.8 + 0.5 * rand();
J = imadjust(J, [], [], gamma);

if rand() < 0.5
    J = fliplr(J);
end

Iaug = J;
end

function [label, conf] = localPredictWeightedKNN(x, Xtrain, ytrain, numClasses, k)
sim = Xtrain * x';
den = sqrt(sum(Xtrain.^2, 2)) * (norm(x) + eps);
sim = sim ./ (den + eps);
[simSorted, idx] = sort(sim, 'descend');
k = min(k, numel(idx));
idx = idx(1:k);
simSorted = simSorted(1:k);

votes = zeros(1, numClasses);
for i = 1:k
    c = ytrain(idx(i));
    w = max(0, simSorted(i));
    votes(c) = votes(c) + w;
end

[bestVote, label] = max(votes);
totalVote = sum(votes) + eps;
conf = bestVote / totalVote;
end

function I2 = localCenterCrop(I)
[h, w] = size(I);
s = min(h, w);
x = floor((w - s) / 2) + 1;
y = floor((h - s) / 2) + 1;
I2 = I(y:y+s-1, x:x+s-1);
end

function filesSorted = localSortFilesByNumericName(files)
names = {files.name};
nums = inf(1, numel(names));
for i = 1:numel(names)
    [~, base, ~] = fileparts(names{i});
    v = str2double(base);
    if ~isnan(v)
        nums(i) = v;
    end
end
[~, order] = sort(nums);
filesSorted = files(order);
end

function order = localSortName(names)
[~, order] = sort(names);
end

function localUpdateProgress(showProgress, hwb, current, total, msg)
if ~showProgress
    return;
end
if isempty(total) || total <= 0
    p = 0;
else
    p = min(1, current / total);
end
if ishandle(hwb)
    waitbar(p, hwb, sprintf('%s: %d/%d (%.1f%%)', msg, current, total, p * 100));
end
if mod(current, 80) == 0 || current == total
    fprintf('[%s] %d/%d (%.1f%%)\n', msg, current, total, p * 100);
end
end
