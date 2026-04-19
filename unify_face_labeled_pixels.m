function unify_face_labeled_pixels(inputRoot, outputRoot, targetSize, toGray)
%UNIFY_FACE_LABELED_PIXELS Normalize image size/pixel format for face_labeled.
%   unify_face_labeled_pixels()
%   unify_face_labeled_pixels(inputRoot, outputRoot, [H W], toGray)
%
% Defaults:
%   inputRoot  = fullfile(pwd, 'face_labeled')
%   outputRoot = fullfile(pwd, 'face_labeled_uniform')
%   targetSize = [160 128]
%   toGray     = true

if nargin < 1 || isempty(inputRoot)
    inputRoot = fullfile(pwd, 'face_labeled');
end
if nargin < 2 || isempty(outputRoot)
    outputRoot = fullfile(pwd, 'face_labeled_uniform');
end
if nargin < 3 || isempty(targetSize)
    targetSize = [160 128];
end
if nargin < 4 || isempty(toGray)
    toGray = true;
end

if ~isfolder(inputRoot)
    error('Input folder not found: %s', inputRoot);
end
if numel(targetSize) ~= 2 || any(targetSize <= 0)
    error('targetSize must be [H W] with positive values.');
end

fileExt = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'};
imds = imageDatastore(inputRoot, ...
    'IncludeSubfolders', true, ...
    'FileExtensions', fileExt, ...
    'LabelSource', 'foldernames');

if isempty(imds.Files)
    error('No image files found under: %s', inputRoot);
end

if ~isfolder(outputRoot)
    mkdir(outputRoot);
end

fprintf('Input: %s\n', inputRoot);
fprintf('Output: %s\n', outputRoot);
fprintf('Target size: [%d %d], toGray=%d\n', targetSize(1), targetSize(2), toGray);
fprintf('Found %d files.\n', numel(imds.Files));

for i = 1:numel(imds.Files)
    srcPath = imds.Files{i};
    I = imread(srcPath);

    if toGray
        if ndims(I) == 3
            I = rgb2gray(I);
        end
    else
        if ndims(I) == 2
            I = cat(3, I, I, I);
        end
    end

    I = imresize(I, targetSize, 'bicubic');

    if ~isa(I, 'uint8')
        I = im2uint8(I);
    end

    relPath = strrep(srcPath, [inputRoot filesep], '');
    [relFolder, baseName, ~] = fileparts(relPath);

    dstFolder = fullfile(outputRoot, relFolder);
    if ~isfolder(dstFolder)
        mkdir(dstFolder);
    end

    dstPath = fullfile(dstFolder, [baseName '.jpg']);
    imwrite(I, dstPath, 'jpg', 'Quality', 95);

    if mod(i, 50) == 0 || i == numel(imds.Files)
        fprintf('Processed %d/%d\n', i, numel(imds.Files));
    end
end

fprintf('Done. Normalized images saved to: %s\n', outputRoot);
end
