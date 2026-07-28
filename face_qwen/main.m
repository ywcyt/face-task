function main()
% MAIN 线性代数人脸识别系统 - 主入口
%
% 运行此函数启动完整的图形界面应用。
% 所有功能通过GUI完成，无命令行操作。
%
% 系统架构:
%   Tab1: 数据管理    - 导入数据集、8:2划分、统计预览
%   Tab2: 预处理      - 批量预处理、分步演示
%   Tab3: PCA特征提取  - SVD实现、平均脸/特征脸/贡献率
%   Tab4: SVM分类识别  - 多分类SVM、批量/单张识别、混淆矩阵
%   Tab5: 实时采集     - 摄像头预览、拍照识别
%   Tab6: 创新模块     - PCA+LDA融合识别、精度对比
%
% 技术决策汇总 (来自需求文档V2.1第十节):
%   C-02: 图像尺寸128×128 (d=16384)
%   C-03: 灰度投影法人脸配准
%   C-04: 检测失败用原图灰度+缩放
%   C-05: 每N帧检测一次(默认5)
%   C-06: SVD实现PCA
%   C-08: 始终启用FitPosterior
%   C-09: 单文件TabGroup
%   C-11: Sw正则化ε=1e-6
%
% 用法:
%   >> main

    % ---- 步骤1: 添加源代码路径 ----
    srcPath = fullfile(fileparts(mfilename('fullpath')), 'src');
    addpath(srcPath);

    % ---- 步骤2: 初始化应用状态 ----
    app = struct();
    app.dataset           = [];       % 数据集结构体 (dataManager输出)
    app.detector          = [];       % 人脸检测器 (vision.CascadeObjectDetector)
    app.preprocessedTrain = {};       % 预处理后的训练图像 (cell of h×w matrices)
    app.trainLabels       = {};       % 训练标签 (cell of strings)
    app.preprocessedTest  = {};       % 预处理后的测试图像
    app.testLabels        = {};       % 测试标签
    app.targetSize        = [128, 128]; % C-02决策
    app.pcaModel          = [];       % PCA模型
    app.svmModel          = [];       % SVM模型
    app.ldaModel          = [];       % LDA模型
    app.ldaSvmModel       = [];       % LDA空间的SVM模型（维度与PCA-SVM不同）
    app.useLDA            = false;    % 是否使用LDA模式
    app.cam               = [];       % RealtimeCapture对象
    app.demoSteps         = [];       % 分步演示结果
    app.demoStep          = 0;        % 当前演示步骤
    app.batchResults      = [];       % 批量测试结果

    % ---- 步骤3: 创建GUI ----
    h = createGUI();

    % 将句柄和状态存储在app结构体中
    app.h = h;

    % 使用guidata机制存储共享状态（所有回调通过guidata访问）
    guidata(h.fig, app);

    % ---- 步骤4: 绑定回调函数 ----
    appCallbacks(h);

    % ---- 步骤5: 记录启动日志 ----
    appLog(app, '=== 线性代数人脸识别系统启动 ===');
    appLog(app, '请点击"数据管理"标签页的"导入数据集"按钮开始');
    appLog(app, '操作流程: 导入数据 → 预处理 → PCA训练 → SVM训练 → 识别');

    % 将app（包含h）保存回guidata
    guidata(h.fig, app);
end
