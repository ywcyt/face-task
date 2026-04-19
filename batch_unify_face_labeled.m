%% Batch normalize face_labeled images (standalone script)
% This script does not modify existing training/recognition programs.

clear; clc;

%% Config
inputRoot = fullfile(pwd, 'face_labeled');
outputRoot = fullfile(pwd, 'face_labeled_uniform');
targetSize = [353, 353];  % [H W]
toGray = true;            % true: grayscale, false: keep/create 3 channels
outputExt = 'jpg';        % jpg | png | bmp
jpgQuality = 95;          % used only when outputExt is jpg

%% Check input
if ~isfolder(inputRoot)
    error('Input folder not found: %s', inputRoot);
end
if numel(targetSize) ~= 2 || any(targetSize <= 0)
    error('targetSize must be [H W] with positive values.');
end

%% Collect files
fileExt = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'};
imds = imageDatastore(inputRoot, ...
    'IncludeSubfolders', true, ...
    'FileExtensions', fileExt, ...
    'LabelSource', 'foldernames');

if isempty(imds.Files)
    error('No images found under: %s', inputRoot);
end

if ~isfolder(outputRoot)
    mkdir(outputRoot);
end

fprintf('Input      : %s\n', inputRoot);
fprintf('Output     : %s\n', outputRoot);
fprintf('Target size: [%d %d]\n', targetSize(1), targetSize(2));
fprintf('toGray     : %d\n', toGray);
fprintf('Total files: %d\n', numel(imds.Files));

%% Process all images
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

    prefix = [inputRoot filesep];
    if startsWith(srcPath, prefix)
        relPath = srcPath(numel(prefix)+1:end);
    else
        [~, n, e] = fileparts(srcPath);
        relPath = [n e];
    end

    [relFolder, baseName, ~] = fileparts(relPath);
    dstFolder = fullfile(outputRoot, relFolder);
    if ~isfolder(dstFolder)
        mkdir(dstFolder);
    end

    switch lower(outputExt)
        case 'jpg'
            dstPath = fullfile(dstFolder, [baseName '.jpg']);
            imwrite(I, dstPath, 'jpg', 'Quality', jpgQuality);
        case 'png'
            dstPath = fullfile(dstFolder, [baseName '.png']);
            imwrite(I, dstPath, 'png');
        case 'bmp'
            dstPath = fullfile(dstFolder, [baseName '.bmp']);
            imwrite(I, dstPath, 'bmp');
        otherwise
            error('Unsupported outputExt: %s', outputExt);
    end

    if mod(i, 50) == 0 || i == numel(imds.Files)
        fprintf('Processed %d/%d\n', i, numel(imds.Files));
    end
end

fprintf('Done. Normalized images are saved to: %s\n', outputRoot);
