function [ok, landmarks, faceBox] = untitled(inputImage)
%UNTITLED Detect face and auto-generate 3 landmarks.
%   [ok, landmarks, faceBox] = untitled(inputImage)
%   inputImage can be an image matrix or an image file path.
%   landmarks format: [x y; x y; x y] -> left eye, right eye, nose.

persistent faceDetectorCART faceDetectorLBP faceDetectorProfile

if isempty(faceDetectorCART)
    minFaceSize = [80, 80];
    faceDetectorCART = vision.CascadeObjectDetector('FrontalFaceCART', ...
        'MergeThreshold', 4, 'MinSize', minFaceSize);
    faceDetectorLBP = vision.CascadeObjectDetector('FrontalFaceLBP', ...
        'MergeThreshold', 4, 'MinSize', minFaceSize);
    faceDetectorProfile = vision.CascadeObjectDetector('ProfileFace', ...
        'MergeThreshold', 4, 'MinSize', minFaceSize);
end

if ischar(inputImage) || isstring(inputImage)
    I = imread(char(inputImage));
else
    I = inputImage;
end

if size(I, 3) == 3
    grayImage = rgb2gray(I);
else
    grayImage = I;
end

allBboxes = faceDetectorCART(grayImage);
if isempty(allBboxes)
    allBboxes = faceDetectorLBP(grayImage);
end
if isempty(allBboxes)
    allBboxes = faceDetectorProfile(grayImage);
end

ok = false;
landmarks = zeros(3, 2);
faceBox = [];

if isempty(allBboxes)
    return;
end

areas = allBboxes(:, 3) .* allBboxes(:, 4);
[~, maxIdx] = max(areas);
faceBox = allBboxes(maxIdx, :);

fx = faceBox(1);
fy = faceBox(2);
fw = faceBox(3);
fh = faceBox(4);

leftEye = [fx + 0.32 * fw, fy + 0.40 * fh];
rightEye = [fx + 0.68 * fw, fy + 0.40 * fh];
nose = [fx + 0.50 * fw, fy + 0.63 * fh];

[h, w] = size(grayImage);
leftEye = localClipPoint(leftEye, w, h);
rightEye = localClipPoint(rightEye, w, h);
nose = localClipPoint(nose, w, h);

landmarks = [leftEye; rightEye; nose];
ok = true;
end

function pt = localClipPoint(pt, maxW, maxH)
pt(1) = min(max(pt(1), 1), maxW);
pt(2) = min(max(pt(2), 1), maxH);
end
