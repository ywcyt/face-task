%% run_FaceRecognition.m
% 人脸识别系统启动脚本
%
% 功能：添加当前目录到 MATLAB 路径，创建并显示主界面
%
% 使用说明：
%   在 MATLAB 命令窗口中直接运行：
%       >> run_FaceRecognition
%
% 依赖模块:
%   MainApp, DataManager, FacePreprocessor, PCAExtractor,
%   LDAExtractor, SVMClassifier, FaceRecognizer, LoggerSingleton

clear; close all; clc;

% 添加当前目录及其子目录到 MATLAB 搜索路径
addpath(pwd);
fprintf('========================================\n');
fprintf('  人脸识别系统 - PCA+LDA Face Recognition\n');
fprintf('  初始化中...\n');
fprintf('========================================\n');

% 创建主应用实例
app = MainApp();

fprintf('系统就绪。\n');
