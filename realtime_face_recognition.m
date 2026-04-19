%% Real-time face recognition (closed-set HOG + weighted kNN)
% 需要先运行 train_face_recognition.m 生成 trainedFaceNet.mat

clear; clc; close all;

%% Configuration
modelPath = fullfile(pwd, 'trainedFaceNet.mat');
fallbackImageDir = fullfile(pwd, 'face origin');

if exist(modelPath, 'file') ~= 2
    error(['Model file not found: %s\n' ...
        'Please run train_face_recognition.m first.'], modelPath);
end

S = load(modelPath);
if ~isfield(S, 'model')
    error('trainedFaceNet.mat does not contain variable "model". Please retrain.');
end
model = S.model;

requiredFields = {'method','faceSize','classNames','kNeighbors','featMu','featSigma','trainFeature','trainLabel'};
for i = 1:numel(requiredFields)
    if ~isfield(model, requiredFields{i})
        error('Model missing field: %s. Please retrain.', requiredFields{i});
    end
end

detectorCART = vision.CascadeObjectDetector('FrontalFaceCART', ...
    'MergeThreshold', 4, 'MinSize', [60 60]);
detectorLBP = vision.CascadeObjectDetector('FrontalFaceLBP', ...
    'MergeThreshold', 5, 'MinSize', [60 60]);

cam = [];
useWebcam = true;
try
    cam = webcam;
catch ME
    useWebcam = false;
    warning(['webcam is unavailable. Switch to image-folder mode.\n' ...
        'Reason: %s'], ME.message);
end

if useWebcam
    cleanupObj = onCleanup(@() cleanupResources(cam, detectorCART, detectorLBP)); %#ok<NASGU>
else
    cleanupObj = onCleanup(@() cleanupResources([], detectorCART, detectorLBP)); %#ok<NASGU>

    imageFiles = [dir(fullfile(fallbackImageDir, '*.jpg')); ...
                  dir(fullfile(fallbackImageDir, '*.jpeg')); ...
                  dir(fullfile(fallbackImageDir, '*.png')); ...
                  dir(fullfile(fallbackImageDir, '*.bmp'))];
    if isempty(imageFiles)
        error(['webcam unavailable and no fallback images found in: %s\n' ...
            'Please install MATLAB Support Package for USB Webcams or put images in this folder.'], ...
            fallbackImageDir);
    end
    frameIdx = 1;
    fprintf('Image-folder mode: %d images from %s\n', numel(imageFiles), fallbackImageDir);
end

hFig = figure('Name', 'Real-time Face Recognition (Closed Set)', 'NumberTitle', 'off');
set(hFig, 'KeyPressFcn', @(src, evt) setappdata(src, 'lastKey', evt.Key));

fprintf('Press q in the figure window to stop.\n');

while ishandle(hFig)
    if useWebcam
        frame = snapshot(cam);
    else
        imgPath = fullfile(fallbackImageDir, imageFiles(frameIdx).name);
        frame = imread(imgPath);
        frameIdx = frameIdx + 1;
        if frameIdx > numel(imageFiles)
            frameIdx = 1;
        end
    end

    gray = frame;
    if size(gray, 3) == 3
        gray = rgb2gray(gray);
    end

    bboxes = detectorCART(gray);
    if isempty(bboxes)
        bboxes = detectorLBP(gray);
    end
    shownFrame = frame;

    if ~isempty(bboxes)
        [~, idx] = max(bboxes(:,3) .* bboxes(:,4));
        bbox = bboxes(idx, :);
        facePatch = imcrop(gray, bbox);

        if ~isempty(facePatch)
            Iproc = localPrepareFacePatch(facePatch, model.faceSize);
            feat = localExtractFeature(Iproc);
            featN = (feat - model.featMu) ./ model.featSigma;
            [predIdx, conf] = localPredictWeightedKNN(featN, model.trainFeature, model.trainLabel, ...
                numel(model.classNames), model.kNeighbors);
            predName = model.classNames{predIdx};
            txt = sprintf('%s (%.2f)', predName, conf);

            shownFrame = insertObjectAnnotation(shownFrame, 'rectangle', bbox, txt, ...
                'TextBoxOpacity', 0.7, 'FontSize', 16);
        end
    end

    imshow(shownFrame);
    drawnow;

    if ~useWebcam
        pause(0.08);
    end

    key = getappdata(hFig, 'lastKey');
    if ischar(key) && strcmpi(key, 'q')
        break;
    end
end

if ishandle(hFig)
    close(hFig);
end

function Iout = localPrepareFacePatch(I, faceSize)
if size(I, 3) == 3
    I = rgb2gray(I);
end
I = im2single(imresize(I, faceSize));
Iout = adapthisteq(I);
end

function feat = localExtractFeature(I)
feat = extractHOGFeatures(I, 'CellSize', [8 8], 'BlockSize', [2 2], 'NumBins', 9);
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
conf = bestVote / (sum(votes) + eps);
end

function cleanupResources(camObj, detectorCART, detectorLBP)
try
    release(detectorCART);
catch
end
try
    release(detectorLBP);
catch
end
try
    if ~isempty(camObj)
        clear camObj;
    end
catch
end
end
