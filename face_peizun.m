% 读取人脸数据库中的每一张图片进行灰度化和尺寸统一
inputFolder = 'D:\bot\face task\face_labeled\'; %替换为实际路径
outputFolder = 'D:\bot\face task\face_final'; % 替换为保存路径
if ~exist(inputFolder, 'dir')
	error('输入文件夹不存在: %s', inputFolder);
end
 % 如果输出文件夹不存在，则创建
if ~exist(outputFolder, 'dir')
mkdir(outputFolder);
end
% 递归获取所有图片（含子文件夹）
imageFiles = [dir(fullfile(inputFolder, '**', '*.jpg')); ...
			  dir(fullfile(inputFolder, '**', '*.jpeg')); ...
			  dir(fullfile(inputFolder, '**', '*.png')); ...
			  dir(fullfile(inputFolder, '**', '*.bmp'))];
imageFiles = imageFiles(~[imageFiles.isdir]);
if isempty(imageFiles)
	error('输入文件夹及其子目录中没有可用图片: %s', inputFolder);
end

hFig = figure('Name', '人脸配准点选', 'NumberTitle', 'off');
% 遍历每张图片
for i = 1:length(imageFiles)
% 读取图片
fileName = imageFiles(i).name;
filePath = fullfile(imageFiles(i).folder, fileName);
B=imread(filePath); % 读取文件夹中的每一张图片 filePath为文件的实际路径
if size(B, 3) == 3
	B = rgb2gray(B);
end
% 先中心裁剪为正方形，再统一缩放到 353x353
[h, w] = size(B);
s = min(h, w);
x0 = floor((w - s) / 2) + 1;
y0 = floor((h - s) / 2) + 1;
B = B(y0:y0+s-1, x0:x0+s-1);
B = imresize(B, [353, 353], 'bicubic');
% 展示配准的图像
figure(hFig);
imshow(B);
title(sprintf('第 %d/%d 张: 依次点击左眼、右眼、鼻尖', i, length(imageFiles)));

% 手动标点
[x1,y1] = ginput(1); % 左眼
[x2,y2] = ginput(1); % 右眼
[x3,y3] = ginput(1); % 鼻子
% [a4,b4]=ginput; % 嘴巴 在使用四组参考点的时候，就需要这一组参考点
% 左眼[102,115],右眼[243,108],鼻子[181,195],嘴巴[182,293] （根据数据库自己标定）
% 计算仿射变换矩阵
T=affinetransMatrix(x1,y1,x2,y2,x3,y3,102,115,243,108,181,195);
% T = affineTransformLeastSquares(a1,b1,a2,b2,a3,b3,a4,b4,102,115,243,108,181,195,182,293);（四组参考
% 点就使用这个函数。
% 获取需要配准图像的尺寸，根据要求，人脸图像应为要求的[353, 353]尺寸，并且已经统一
m = 353; n = 353; 
outputSize = [m, n]; % 注意这个尺寸的描述与图像坐标系是相反的，m表示行数，n表示列数
% 使用仿射变换矩阵计算坐标，进行图像校准
C = applyAffineTransform(B, T, outputSize);
% 储存配准之后的图像
relativeFolder = strrep(imageFiles(i).folder, inputFolder, '');
if startsWith(relativeFolder, filesep)
	relativeFolder = relativeFolder(2:end);
end
saveSubFolder = fullfile(outputFolder, relativeFolder);
if ~exist(saveSubFolder, 'dir')
	mkdir(saveSubFolder);
end
savePath = fullfile(saveSubFolder, fileName); % 保留原子目录和文件名
imwrite(C, savePath);
end

if ishandle(hFig)
	close(hFig);
end
