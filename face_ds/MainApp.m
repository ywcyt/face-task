classdef MainApp < handle
    % MainApp  人脸识别系统主界面 (App Designer-style, uifigure with tabs)
    %
    %   整合 DataManager, FacePreprocessor, PCAExtractor, LDAExtractor,
    %   SVMClassifier, FaceRecognizer, LoggerSingleton 七大模块。
    %
    %   7 个标签页:
    %       1. 数据管理
    %       2. 人脸预处理
    %       3. PCA特征提取
    %       4. SVM分类识别
    %       5. 实时采集识别
    %       6. 创新模块PCA+LDA
    %       7. 系统日志

    % =====================================================================
    % 私有属性
    % =====================================================================
    properties (Access = private)
        % ---- 模块实例 ----
        dataManager      DataManager
        facePreprocessor FacePreprocessor
        pcaExtractor     PCAExtractor
        ldaExtractor     LDAExtractor
        svmClassifier    SVMClassifier
        faceRecognizer   FaceRecognizer
        logger                         % LoggerSingleton handle

        % ---- 标签映射 ----
        labelMap          % containers.Map:  人名 -> 整数标签
        labelNames  cell  % {1xC}            整数标签 -> 人名
        nPeople     (1,1) double = 0

        % ---- 数据集路径 / 标签 ----
        trainPaths      cell   % {Ntrain x 1}
        trainLabelsCell cell   % {Ntrain x 1}  原始人名
        testPaths       cell   % {Ntest  x 1}
        testLabelsCell  cell   % {Ntest  x 1}
        trainLabelsNum  double % Ntrain x 1    数值标签
        testLabelsNum   double % Ntest  x 1
        datasetStats    struct

        % ---- 预处理结果 ----
        trainResults struct    % preprocessBatch 输出 (训练集)
        testResults  struct    % preprocessBatch 输出 (测试集)
        imgSize      (1,2) double = [64, 64]

        % ---- 数据矩阵 (PCA 用: D x N) ----
        trainDataMatrix double
        testDataMatrix  double

        % ---- 特征 ----
        pcaFeaturesTrain double  % k x Ntrain
        pcaFeaturesTest  double  % k x Ntest
        ldaFeaturesTrain double  % m x Ntrain
        ldaFeaturesTest  double  % m x Ntest
        svmTrainFeat     double  % Ntrain x D (SVM 用)
        svmTestFeat      double  % Ntest  x D

        % ---- 逐步演示状态 ----
        demoStepRecords cell      % Nx2 {name, img}
        demoStepIndex   (1,1) double = 0
        demoOriginalImg           % 原始图像

        % ---- 摄像头 ----
        cam                       % webcam 对象
        camTimer                  % timer 对象
        isCameraOn  (1,1) logical = false

        % ---- UI 组件句柄 ----
        UI = struct('fig', [])
    end

    % =====================================================================
    % 公开方法
    % =====================================================================
    methods

        % =================================================================
        % 构造函数
        % =================================================================
        function obj = MainApp()
            % MainApp  构造函数 — 初始化所有模块并创建 UI

            % 初始化模块
            obj.dataManager      = DataManager();
            obj.facePreprocessor = FacePreprocessor([64, 64]);
            obj.pcaExtractor     = PCAExtractor();
            obj.ldaExtractor     = LDAExtractor(33);
            obj.svmClassifier    = SVMClassifier();
            obj.faceRecognizer   = FaceRecognizer();
            obj.logger           = LoggerSingleton.getInstance();

            % 人脸识别默认模式
            obj.faceRecognizer.setMode('pca');

            obj.imgSize = [64, 64];

            % 创建 UI
            obj.createUI();

            obj.logger.log('MainApp 初始化完成');
        end

        % =================================================================
        % UI 创建 — 主框架
        % =================================================================
        function createUI(obj)
            fig = uifigure('Name', '人脸识别系统 - PCA+LDA Face Recognition', ...
                'Position', [100, 100, 1200, 800], ...
                'Resize', 'on', ...
                'CloseRequestFcn', @(h, e) obj.closeCallback());
            obj.UI.fig = fig;

            tg = uitabgroup(fig, 'Position', [5, 5, 1190, 760]);
            obj.UI.tabGroup = tg;

            obj.createTab1DataManagement(tg);
            obj.createTab2Preprocessing(tg);
            obj.createTab3PCA(tg);
            obj.createTab4SVM(tg);
            obj.createTab5Camera(tg);
            obj.createTab6Innovation(tg);
            obj.createTab7Log(tg);
        end

        % =================================================================
        % TAB 1 — 数据管理
        % =================================================================
        function createTab1DataManagement(obj, tg)
            tab = uitab(tg, 'Title', '数据管理');
            gl = uigridlayout(tab, [6, 4], ...
                'RowHeight', {'fit', 180, '1x', 30, 'fit', 'fit'}, ...
                'ColumnWidth', {'1x', '1x', '1x', '1x'}, ...
                'Padding', [8, 8, 8, 8]);

            % ---- 第 1 行: 导入按钮 + 路径标签 ----
            pImport = uipanel(gl, 'Title', '数据集操作');
            pImport.Layout.Row = 1;
            pImport.Layout.Column = [1, 4];
            glImport = uigridlayout(pImport, [1, 4], ...
                'ColumnWidth', {120, '1x', 120, 120}, ...
                'Padding', [5, 5, 5, 5]);

            uibutton(glImport, 'Text', '导入数据集', ...
                'ButtonPushedFcn', @(h, e) obj.importDatasetCallback());

            obj.UI.tab1.pathLabel = uilabel(glImport, ...
                'Text', '未选择数据集', 'FontColor', [0.5, 0.5, 0.5]);

            uibutton(glImport, 'Text', '划分数据集 (8:2)', ...
                'ButtonPushedFcn', @(h, e) obj.splitDatasetCallback());

            uibutton(glImport, 'Text', '导出划分文件', ...
                'ButtonPushedFcn', @(h, e) obj.exportSplitCallback());

            % ---- 第 2 行: 统计表格 ----
            pStats = uipanel(gl, 'Title', '数据集统计');
            pStats.Layout.Row = 2;
            pStats.Layout.Column = [1, 3];
            obj.UI.tab1.statsTable = uitable(pStats, ...
                'ColumnName', {'指标', '数值'}, ...
                'ColumnWidth', {180, 300}, ...
                'Data', cell(0, 2), ...
                'Position', [10, 10, 560, 160]);

            % ---- 第 2-3 行: 图像预览 ----
            pPreview = uipanel(gl, 'Title', '图像预览');
            pPreview.Layout.Row = [2, 3];
            pPreview.Layout.Column = 4;
            glPreview = uigridlayout(pPreview, [2, 1], ...
                'RowHeight', {'fit', '1x'}, ...
                'Padding', [3, 3, 3, 3]);

            obj.UI.tab1.personList = uilistbox(glPreview, ...
                'Items', {}, ...
                'ValueChangedFcn', @(h, e) obj.previewImagesCallback());

            obj.UI.tab1.previewAxes = uiaxes(glPreview);

            % ---- 第 3 行: 每人详情 (占位, 可扩展) ----
            pDetail = uipanel(gl, 'Title', '每人详情');
            pDetail.Layout.Row = 3;
            pDetail.Layout.Column = [1, 3];
            obj.UI.tab1.detailTable = uitable(pDetail, ...
                'ColumnName', {'人名', '图片数'}, ...
                'ColumnWidth', {180, 100}, ...
                'Data', cell(0, 2), ...
                'Position', [10, 10, 560, 180]);

            % ---- 第 4 行: 状态条 ----
            obj.UI.tab1.statusLabel = uilabel(gl, ...
                'Text', '就绪', ...
                'FontAngle', 'italic', ...
                'FontColor', [0.3, 0.3, 0.3]);
            obj.UI.tab1.statusLabel.Layout.Row = 5;
            obj.UI.tab1.statusLabel.Layout.Column = [1, 4];

            obj.logger.log('Tab 数据管理 已创建');
        end

        % =================================================================
        % TAB 2 — 人脸预处理
        % =================================================================
        function createTab2Preprocessing(obj, tg)
            tab = uitab(tg, 'Title', '人脸预处理');
            gl = uigridlayout(tab, [4, 4], ...
                'RowHeight', {'fit', '1x', '1x', 40}, ...
                'ColumnWidth', {'fit', '1x', '1x', 'fit'}, ...
                'Padding', [8, 8, 8, 8]);

            % ---- 第 1 行: 参数 + 操作 ----
            pCtrl = uipanel(gl, 'Title', '预处理控制');
            pCtrl.Layout.Row = 1;
            pCtrl.Layout.Column = [1, 4];
            glCtrl = uigridlayout(pCtrl, [1, 6], ...
                'ColumnWidth', {80, 60, 15, 120, 120, '1x'}, ...
                'Padding', [5, 5, 5, 5]);

            uilabel(glCtrl, 'Text', '目标尺寸:');
            obj.UI.tab2.targetSizeEdit = uieditfield(glCtrl, 'numeric', ...
                'Value', 64, 'Limits', [16, 256]);

            uibutton(glCtrl, 'Text', '批量预处理', ...
                'ButtonPushedFcn', @(h, e) obj.batchPreprocessCallback());

            uibutton(glCtrl, 'Text', '选择图像演示', ...
                'ButtonPushedFcn', @(h, e) obj.demoSelectImageCallback());

            % ---- 第 2 行: 前后对比 (左右各一) ----
            pBefore = uipanel(gl, 'Title', '处理前');
            pBefore.Layout.Row = 2;
            pBefore.Layout.Column = [1, 2];
            obj.UI.tab2.beforeAxes = uiaxes(pBefore, ...
                'Position', [10, 10, 280, 220]);

            pAfter = uipanel(gl, 'Title', '处理后');
            pAfter.Layout.Row = 2;
            pAfter.Layout.Column = [3, 4];
            obj.UI.tab2.afterAxes = uiaxes(pAfter, ...
                'Position', [10, 10, 280, 220]);

            % ---- 第 3 行: 逐步演示 ----
            pDemo = uipanel(gl, 'Title', '逐步演示');
            pDemo.Layout.Row = 3;
            pDemo.Layout.Column = [1, 4];
            glDemo = uigridlayout(pDemo, [2, 4], ...
                'RowHeight', {'1x', 36}, ...
                'ColumnWidth', {80, '1x', 100, 100}, ...
                'Padding', [5, 5, 5, 5]);

            obj.UI.tab2.demoStepName = uilabel(glDemo, ...
                'Text', '请选择一张图像开始演示', ...
                'FontWeight', 'bold', ...
                'FontColor', [0.2, 0.4, 0.8]);
            obj.UI.tab2.demoStepName.Layout.Row = 1;
            obj.UI.tab2.demoStepName.Layout.Column = [1, 4];

            obj.UI.tab2.demoAxes = uiaxes(glDemo);
            obj.UI.tab2.demoAxes.Layout.Row = 1;
            obj.UI.tab2.demoAxes.Layout.Column = [1, 4];
            obj.UI.tab2.demoAxes.Visible = 'off';

            % 放到第 2 行
            uibutton(glDemo, 'Text', '< 上一步', ...
                'ButtonPushedFcn', @(h, e) obj.demoPrevCallback());
            uibutton(glDemo, 'Text', '下一步 >', ...
                'ButtonPushedFcn', @(h, e) obj.demoNextCallback());
            uilabel(glDemo, 'Text', '');
            obj.UI.tab2.demoStepInfo = uilabel(glDemo, ...
                'Text', '0 / 0', ...
                'HorizontalAlignment', 'right');

            % ---- 第 4 行: 进度 ----
            obj.UI.tab2.progressLabel = uilabel(gl, 'Text', '');
            obj.UI.tab2.progressLabel.Layout.Row = 4;
            obj.UI.tab2.progressLabel.Layout.Column = [1, 4];

            obj.logger.log('Tab 人脸预处理 已创建');
        end

        % =================================================================
        % TAB 3 — PCA特征提取
        % =================================================================
        function createTab3PCA(obj, tg)
            tab = uitab(tg, 'Title', 'PCA特征提取');
            gl = uigridlayout(tab, [5, 6], ...
                'RowHeight', {'fit', '1x', '1x', 'fit', 'fit'}, ...
                'ColumnWidth', {'1x', '1x', '1x', '1x', '1x', '1x'}, ...
                'Padding', [8, 8, 8, 8]);

            % ---- 第 1 行: 控制 ----
            pCtrl = uipanel(gl, 'Title', 'PCA参数');
            pCtrl.Layout.Row = 1;
            pCtrl.Layout.Column = [1, 6];
            glCtrl = uigridlayout(pCtrl, [1, 8], ...
                'ColumnWidth', {100, 120, 80, 200, 80, 200, 15, 120}, ...
                'Padding', [5, 5, 5, 5]);

            uilabel(glCtrl, 'Text', '模式:');
            obj.UI.tab3.modeDrop = uidropdown(glCtrl, ...
                'Items', {'固定K值', '方差贡献率'}, ...
                'Value', '固定K值', ...
                'ValueChangedFcn', @(h, e) obj.pcaModeChangedCallback());

            uilabel(glCtrl, 'Text', 'K值:');
            obj.UI.tab3.kSlider = uislider(glCtrl, ...
                'Limits', [1, 263], 'Value', 50, ...
                'MajorTicks', [1, 50, 100, 150, 200, 263]);

            uilabel(glCtrl, 'Text', '方差阈值:');
            obj.UI.tab3.varSlider = uislider(glCtrl, ...
                'Limits', [80, 99.9], 'Value', 95, ...
                'MajorTicks', [80, 85, 90, 95, 99, 99.9], ...
                'Visible', 'off');

            uibutton(glCtrl, 'Text', '训练PCA', ...
                'ButtonPushedFcn', @(h, e) obj.trainPCACallback());

            % ---- 第 2 行: 平均脸 + 特征脸网格 ----
            pMean = uipanel(gl, 'Title', '平均脸');
            pMean.Layout.Row = 2;
            pMean.Layout.Column = [1, 2];
            obj.UI.tab3.meanAxes = uiaxes(pMean);

            pEigen = uipanel(gl, 'Title', '特征脸 (Eigenfaces)');
            pEigen.Layout.Row = 2;
            pEigen.Layout.Column = [3, 6];
            obj.UI.tab3.eigenAxes = uiaxes(pEigen);

            % ---- 第 3 行: 方差贡献率曲线 ----
            pVar = uipanel(gl, 'Title', '方差贡献率');
            pVar.Layout.Row = 3;
            pVar.Layout.Column = [1, 6];
            obj.UI.tab3.varAxes = uiaxes(pVar);

            % ---- 第 4 行: 投影信息 ----
            obj.UI.tab3.infoLabel = uilabel(gl, ...
                'Text', 'PCA 未训练', ...
                'FontColor', [0.4, 0.4, 0.4]);
            obj.UI.tab3.infoLabel.Layout.Row = 4;
            obj.UI.tab3.infoLabel.Layout.Column = [1, 6];

            obj.logger.log('Tab PCA特征提取 已创建');
        end

        % =================================================================
        % TAB 4 — SVM分类识别
        % =================================================================
        function createTab4SVM(obj, tg)
            tab = uitab(tg, 'Title', 'SVM分类识别');
            gl = uigridlayout(tab, [5, 6], ...
                'RowHeight', {'fit', 'fit', '1x', 'fit', 'fit'}, ...
                'ColumnWidth', {'1x', '1x', '1x', '1x', '1x', '1x'}, ...
                'Padding', [8, 8, 8, 8]);

            % ---- 第 1 行: SVM 参数 ----
            pSVM = uipanel(gl, 'Title', 'SVM参数');
            pSVM.Layout.Row = 1;
            pSVM.Layout.Column = [1, 6];
            glSVM = uigridlayout(pSVM, [1, 10], ...
                'ColumnWidth', {60, 120, 60, 80, 40, 120, 120, 120, 120, '1x'}, ...
                'Padding', [5, 5, 5, 5]);

            uilabel(glSVM, 'Text', '核函数:');
            obj.UI.tab4.kernelDrop = uidropdown(glSVM, ...
                'Items', {'linear', 'rbf', 'poly', 'sigmoid'}, ...
                'Value', 'rbf');

            uilabel(glSVM, 'Text', 'C 值:');
            obj.UI.tab4.cEdit = uieditfield(glSVM, 'numeric', ...
                'Value', 1.0, 'Limits', [1e-6, 1e6]);

            uibutton(glSVM, 'Text', '训练SVM', ...
                'ButtonPushedFcn', @(h, e) obj.trainSVMCallback());

            uibutton(glSVM, 'Text', '批量测试', ...
                'ButtonPushedFcn', @(h, e) obj.batchTestCallback());

            uibutton(glSVM, 'Text', '保存模型', ...
                'ButtonPushedFcn', @(h, e) obj.saveModelCallback());

            uibutton(glSVM, 'Text', '加载模型', ...
                'ButtonPushedFcn', @(h, e) obj.loadModelCallback());

            % ---- 第 2 行: 准确率 + 单张测试 ----
            pAcc = uipanel(gl, 'Title', '测试结果');
            pAcc.Layout.Row = 2;
            pAcc.Layout.Column = [1, 2];
            glAcc = uigridlayout(pAcc, [3, 2], ...
                'RowHeight', {'fit', 'fit', 'fit'}, ...
                'ColumnWidth', {80, '1x'}, ...
                'Padding', [5, 5, 5, 5]);

            uilabel(glAcc, 'Text', '准确率:');
            obj.UI.tab4.accuracyLabel = uilabel(glAcc, ...
                'Text', '--', 'FontSize', 18, 'FontWeight', 'bold', ...
                'FontColor', [0, 0.5, 0]);

            uilabel(glAcc, 'Text', '测试样本:');
            obj.UI.tab4.testCountLabel = uilabel(glAcc, 'Text', '--');

            uilabel(glAcc, 'Text', '正确数:');
            obj.UI.tab4.correctLabel = uilabel(glAcc, 'Text', '--');

            % 单张测试区域
            pSingle = uipanel(gl, 'Title', '单张识别');
            pSingle.Layout.Row = 2;
            pSingle.Layout.Column = [3, 4];
            glSingle = uigridlayout(pSingle, [4, 2], ...
                'RowHeight', {'fit', 'fit', 'fit', 'fit'}, ...
                'ColumnWidth', {80, '1x'}, ...
                'Padding', [5, 5, 5, 5]);

            uibutton(glSingle, 'Text', '选择图片', ...
                'ButtonPushedFcn', @(h, e) obj.selectImageCallback());

            uibutton(glSingle, 'Text', '识别', ...
                'ButtonPushedFcn', @(h, e) obj.recognizeSingleCallback());

            uilabel(glSingle, 'Text', '识别结果:');
            obj.UI.tab4.resultLabel = uilabel(glSingle, ...
                'Text', '--', 'FontSize', 14, 'FontWeight', 'bold');

            uilabel(glSingle, 'Text', '置信度:');
            obj.UI.tab4.confidenceLabel = uilabel(glSingle, 'Text', '--');

            uilabel(glSingle, 'Text', '耗时:');
            obj.UI.tab4.timeLabel = uilabel(glSingle, 'Text', '--');

            % ---- 第 3 行: 混淆矩阵 ----
            pCM = uipanel(gl, 'Title', '混淆矩阵');
            pCM.Layout.Row = 3;
            pCM.Layout.Column = [1, 3];
            obj.UI.tab4.cmAxes = uiaxes(pCM);

            pImage = uipanel(gl, 'Title', '待识别图像');
            pImage.Layout.Row = 3;
            pImage.Layout.Column = 4;
            obj.UI.tab4.singleImageAxes = uiaxes(pImage);

            % 占位
            obj.UI.tab4.singlePath = '';

            obj.logger.log('Tab SVM分类识别 已创建');
        end

        % =================================================================
        % TAB 5 — 实时采集识别
        % =================================================================
        function createTab5Camera(obj, tg)
            tab = uitab(tg, 'Title', '实时采集识别');
            gl = uigridlayout(tab, [3, 4], ...
                'RowHeight', {'1x', 'fit', 'fit'}, ...
                'ColumnWidth', {'1x', 200, 200, 200}, ...
                'Padding', [8, 8, 8, 8]);

            % ---- 第 1 行: 摄像头预览 (大, 跨列) ----
            pCam = uipanel(gl, 'Title', '摄像头预览');
            pCam.Layout.Row = 1;
            pCam.Layout.Column = [1, 3];
            obj.UI.tab5.camAxes = uiaxes(pCam);

            pResult = uipanel(gl, 'Title', '识别结果');
            pResult.Layout.Row = 1;
            pResult.Layout.Column = 4;
            glResult = uigridlayout(pResult, [6, 2], ...
                'RowHeight', {'fit', 'fit', 'fit', 'fit', 'fit', '1x'}, ...
                'ColumnWidth', {70, '1x'}, ...
                'Padding', [5, 5, 5, 5]);

            uilabel(glResult, 'Text', '姓名:', 'FontWeight', 'bold');
            obj.UI.tab5.nameLabel = uilabel(glResult, ...
                'Text', '--', 'FontSize', 16, 'FontWeight', 'bold', ...
                'FontColor', [0, 0.4, 0.8]);

            uilabel(glResult, 'Text', '置信度:', 'FontWeight', 'bold');
            obj.UI.tab5.confLabel = uilabel(glResult, 'Text', '--', ...
                'FontSize', 14, 'FontColor', [0, 0.6, 0]);

            uilabel(glResult, 'Text', '时间:', 'FontWeight', 'bold');
            obj.UI.tab5.timeLabel2 = uilabel(glResult, 'Text', '--');

            uilabel(glResult, 'Text', '预处理步骤:', 'FontWeight', 'bold');
            obj.UI.tab5.stepThumbAxes = uiaxes(glResult);
            obj.UI.tab5.stepThumbAxes.Layout.Row = 4;
            obj.UI.tab5.stepThumbAxes.Layout.Column = [1, 2];
            obj.UI.tab5.stepThumbAxes.Layout.Row = [4, 6];

            % ---- 第 2 行: 控制按钮 ----
            obj.UI.tab5.camToggle = uibutton(gl, 'Text', '打开摄像头', ...
                'ButtonPushedFcn', @(h, e) obj.cameraToggleCallback());
            obj.UI.tab5.camToggle.Layout.Row = 2;
            obj.UI.tab5.camToggle.Layout.Column = 2;

            obj.UI.tab5.captureBtn = uibutton(gl, 'Text', '拍照识别', ...
                'FontSize', 16, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.9, 0.3, 0.2], ...
                'FontColor', 'white', ...
                'ButtonPushedFcn', @(h, e) obj.captureRecognizeCallback());
            obj.UI.tab5.captureBtn.Layout.Row = 2;
            obj.UI.tab5.captureBtn.Layout.Column = 3;

            obj.logger.log('Tab 实时采集识别 已创建');
        end

        % =================================================================
        % TAB 6 — 创新模块 PCA+LDA
        % =================================================================
        function createTab6Innovation(obj, tg)
            tab = uitab(tg, 'Title', '创新模块PCA+LDA');
            gl = uigridlayout(tab, [5, 6], ...
                'RowHeight', {'fit', '1x', '1x', 'fit', 'fit'}, ...
                'ColumnWidth', {'1x', '1x', '1x', '1x', '1x', '1x'}, ...
                'Padding', [8, 8, 8, 8]);

            % ---- 第 1 行: 模式切换 + 操作 ----
            pCtrl = uipanel(gl, 'Title', '模式控制');
            pCtrl.Layout.Row = 1;
            pCtrl.Layout.Column = [1, 6];
            glCtrl = uigridlayout(pCtrl, [1, 6], ...
                'ColumnWidth', {140, 140, 20, 120, 120, '1x'}, ...
                'Padding', [5, 5, 5, 5]);

            obj.UI.tab6.modeGroup = uibuttongroup(glCtrl, ...
                'Title', '识别模式');
            obj.UI.tab6.modeRadioPCA = uiradiobutton(obj.UI.tab6.modeGroup, ...
                'Text', 'PCA模式', 'Value', true, ...
                'Position', [10, 10, 100, 20]);
            obj.UI.tab6.modeRadioPCALDA = uiradiobutton(obj.UI.tab6.modeGroup, ...
                'Text', 'PCA+LDA模式', ...
                'Position', [10, 30, 120, 20]);

            uibutton(glCtrl, 'Text', '训练LDA', ...
                'ButtonPushedFcn', @(h, e) obj.trainLDACallback());

            uibutton(glCtrl, 'Text', '模式对比测试', ...
                'ButtonPushedFcn', @(h, e) obj.compareModesCallback());

            % ---- 第 2 行: Fisherface + 散度矩阵 ----
            pFish = uipanel(gl, 'Title', 'Fisherface (LDA特征脸)');
            pFish.Layout.Row = 2;
            pFish.Layout.Column = [1, 3];
            obj.UI.tab6.fisherAxes = uiaxes(pFish);

            pScatter = uipanel(gl, 'Title', '散度矩阵热图');
            pScatter.Layout.Row = 2;
            pScatter.Layout.Column = [4, 6];
            obj.UI.tab6.scatterAxes = uiaxes(pScatter);

            % ---- 第 3 行: 对比柱状图 + 精度标签 ----
            pComp = uipanel(gl, 'Title', '精度对比');
            pComp.Layout.Row = 3;
            pComp.Layout.Column = [1, 4];
            obj.UI.tab6.compAxes = uiaxes(pComp);

            pAcc = uipanel(gl, 'Title', '精度数据');
            pAcc.Layout.Row = 3;
            pAcc.Layout.Column = [5, 6];
            glAcc = uigridlayout(pAcc, [4, 2], ...
                'RowHeight', {'fit', 'fit', 'fit', 'fit'}, ...
                'ColumnWidth', {90, '1x'}, ...
                'Padding', [8, 8, 8, 8]);

            uilabel(glAcc, 'Text', 'PCA 精度:', 'FontWeight', 'bold');
            obj.UI.tab6.pcaAccLabel = uilabel(glAcc, ...
                'Text', '--', 'FontSize', 14);

            uilabel(glAcc, 'Text', 'PCA+LDA 精度:', 'FontWeight', 'bold');
            obj.UI.tab6.pcaLdaAccLabel = uilabel(glAcc, ...
                'Text', '--', 'FontSize', 14, 'FontColor', [0.8, 0.2, 0.2]);

            uilabel(glAcc, 'Text', '提升:', 'FontWeight', 'bold');
            obj.UI.tab6.improveLabel = uilabel(glAcc, ...
                'Text', '--', 'FontSize', 16, 'FontWeight', 'bold');

            obj.logger.log('Tab 创新模块PCA+LDA 已创建');
        end

        % =================================================================
        % TAB 7 — 系统日志
        % =================================================================
        function createTab7Log(obj, tg)
            tab = uitab(tg, 'Title', '系统日志');
            gl = uigridlayout(tab, [2, 3], ...
                'RowHeight', {'1x', 40}, ...
                'ColumnWidth', {'1x', 120, 120}, ...
                'Padding', [8, 8, 8, 8]);

            % ---- 第 1 行: 日志文本框 ----
            obj.UI.tab7.logArea = uitextarea(gl, ...
                'Value', {''}, ...
                'Editable', 'off', ...
                'FontName', 'Consolas', ...
                'FontSize', 11);
            obj.UI.tab7.logArea.Layout.Row = 1;
            obj.UI.tab7.logArea.Layout.Column = [1, 3];

            % 将日志组件附加到 LoggerSingleton
            obj.logger.attachTextArea(obj.UI.tab7.logArea);

            % ---- 第 2 行: 按钮 ----
            uibutton(gl, 'Text', '清除日志', ...
                'ButtonPushedFcn', @(h, e) obj.clearLogCallback());
            uibutton(gl, 'Text', '导出日志', ...
                'ButtonPushedFcn', @(h, e) obj.exportLogCallback());

            obj.logger.log('Tab 系统日志 已创建');
        end

        % =================================================================
        % 辅助方法 — 数据处理
        % =================================================================
        function buildLabelMap(obj)
            % buildLabelMap  根据 dataManager.labels 构建标签映射
            uniqueLabels = unique(obj.dataManager.labels, 'stable');
            obj.nPeople = length(uniqueLabels);
            obj.labelNames = uniqueLabels;
            obj.labelMap = containers.Map(uniqueLabels, 1:obj.nPeople);
        end

        function stack = imgsToStack(obj, results)
            % imgsToStack  将 preprocessBatch 结果转换为 HxWxN 堆叠
            n = length(results);
            if n == 0
                stack = [];
                return;
            end
            h = obj.imgSize(1);
            w = obj.imgSize(2);
            stack = zeros(h, w, n);
            for i = 1:n
                if results(i).success && ~isempty(results(i).processedImg)
                    stack(:, :, i) = results(i).processedImg;
                end
            end
        end

        function mat = stackToMatrix(obj, stack)
            % stackToMatrix  HxWxN -> DxN  (D = H*W)
            [h, w, n] = size(stack);
            mat = zeros(h * w, n);
            for i = 1:n
                img = stack(:, :, i);
                mat(:, i) = img(:);
            end
        end

        function name = labelToName(obj, labelNum)
            % labelToName  数值标签 -> 人名
            if labelNum >= 1 && labelNum <= length(obj.labelNames)
                name = obj.labelNames{labelNum};
            else
                name = sprintf('未知(%d)', labelNum);
            end
        end

        % =================================================================
        % 回调 — TAB 1 数据管理
        % =================================================================
        function importDatasetCallback(obj)
            folder = uigetdir('', '选择人脸数据集根目录');
            if folder == 0
                return;
            end

            try
                obj.logger.log(['导入数据集: ' folder]);
                obj.dataManager.importDataset(folder);
                obj.UI.tab1.pathLabel.Text = folder;
                obj.UI.tab1.pathLabel.FontColor = [0, 0, 0];

                % 构建标签映射
                obj.buildLabelMap();

                % 更新统计
                obj.datasetStats = obj.dataManager.getStatistics();
                obj.updateStatsTable();

                % 更新人名列
                names = obj.datasetStats.imagesPerPerson;
                nameList = cell(length(names), 1);
                for i = 1:length(names)
                    nameList{i} = sprintf('%s (%d张)', names(i).name, names(i).count);
                end
                obj.UI.tab1.personList.Items = nameList;
                if ~isempty(nameList)
                    obj.UI.tab1.personList.Value = nameList{1};
                end

                % 默认划分
                obj.dataManager.splitDataset(8);
                obj.updateStatsTable();

                obj.UI.tab1.statusLabel.Text = ...
                    sprintf('数据集导入完成: %d 张, %d 人', ...
                    obj.datasetStats.totalImages, obj.nPeople);
                obj.logger.log(sprintf('数据集导入完成: %d张, %d人', ...
                    obj.datasetStats.totalImages, obj.nPeople));

                % 更新详情表
                detailData = cell(length(names), 2);
                for i = 1:length(names)
                    detailData{i, 1} = names(i).name;
                    detailData{i, 2} = names(i).count;
                end
                obj.UI.tab1.detailTable.Data = detailData;

            catch ME
                uialert(obj.UI.fig, ME.message, '导入错误');
                obj.logger.log(['导入失败: ' ME.message]);
            end
        end

        function splitDatasetCallback(obj)
            try
                if isempty(obj.dataManager.imagePaths)
                    uialert(obj.UI.fig, '请先导入数据集', '错误');
                    return;
                end
                obj.dataManager.splitDataset(8);
                obj.datasetStats = obj.dataManager.getStatistics();
                obj.updateStatsTable();

                obj.UI.tab1.statusLabel.Text = ...
                    sprintf('划分完成: 训练 %d / 测试 %d', ...
                    obj.datasetStats.trainCount, obj.datasetStats.testCount);
                obj.logger.log(sprintf('数据集划分完成: 训练%d 测试%d', ...
                    obj.datasetStats.trainCount, obj.datasetStats.testCount));

                % 获取路径
                [obj.trainPaths, obj.trainLabelsCell, ...
                 obj.testPaths, obj.testLabelsCell] = obj.dataManager.getTrainTestSets();
                obj.trainLabelsNum = cellfun(@(l) obj.labelMap(l), obj.trainLabelsCell);
                obj.testLabelsNum  = cellfun(@(l) obj.labelMap(l), obj.testLabelsCell);

            catch ME
                uialert(obj.UI.fig, ME.message, '划分错误');
            end
        end

        function exportSplitCallback(obj)
            try
                if isempty(obj.dataManager.trainIdx)
                    uialert(obj.UI.fig, '请先划分数据集', '错误');
                    return;
                end
                [file, path] = uiputfile('*.mat', '保存划分文件', 'dataset_split.mat');
                if file == 0
                    return;
                end
                obj.dataManager.exportSplit(fullfile(path, file));
                obj.UI.tab1.statusLabel.Text = ['已保存: ' fullfile(path, file)];
                obj.logger.log(['划分已导出: ' fullfile(path, file)]);
            catch ME
                uialert(obj.UI.fig, ME.message, '导出错误');
            end
        end

        function previewImagesCallback(obj)
            try
                items = obj.UI.tab1.personList.Items;
                val  = obj.UI.tab1.personList.Value;
                if isempty(items) || isempty(val)
                    return;
                end
                % 从 listbox value 提取人名
                idx = find(strcmp(items, val), 1);
                if isempty(idx)
                    idx = 1;
                end

                % 调用 previewImages
                previewData = obj.dataManager.previewImages(idx, 5);
                if isempty(previewData)
                    return;
                end

                % 使用 imtile 拼接显示
                ax = obj.UI.tab1.previewAxes;
                nShow = min(length(previewData), 5);
                imgCell = cell(1, nShow);
                for i = 1:nShow
                    if ~isempty(previewData(i).data)
                        imgCell{i} = im2uint8(previewData(i).data);
                    else
                        imgCell{i} = zeros(64, 64, 'uint8');
                    end
                end
                try
                    tiledImg = imtile(imgCell, 'GridSize', [1, nShow]);
                    imshow(tiledImg, 'Parent', ax);
                catch
                    % fallback: 显示第一张
                    imshow(imgCell{1}, 'Parent', ax);
                end
                title(ax, val);

            catch ME
                % silent
            end
        end

        function updateStatsTable(obj)
            s = obj.datasetStats;
            data = {};
            data(end+1, :) = {'图片总数', num2str(s.totalImages)};
            data(end+1, :) = {'人数', num2str(s.numPeople)};
            data(end+1, :) = {'图像尺寸', sprintf('%d x %d', s.imgSize(1), s.imgSize(2))};
            if ~isempty(s.trainCount)
                data(end+1, :) = {'训练集', num2str(s.trainCount)};
                data(end+1, :) = {'测试集', num2str(s.testCount)};
                data(end+1, :) = {'划分比例', sprintf('%.1f%%', s.splitRatio * 100)};
            end
            obj.UI.tab1.statsTable.Data = data;
        end

        % =================================================================
        % 回调 — TAB 2 人脸预处理
        % =================================================================
        function batchPreprocessCallback(obj)
            if isempty(obj.trainPaths)
                uialert(obj.UI.fig, '请先在"数据管理"中导入并划分数据集', '错误');
                return;
            end

            targetSz = obj.UI.tab2.targetSizeEdit.Value;
            obj.facePreprocessor.targetSize = [targetSz, targetSz];
            obj.imgSize = [targetSz, targetSz];
            obj.pcaExtractor.setImageSize(targetSz, targetSz);

            try
                obj.logger.log('开始批量预处理...');
                obj.UI.tab2.progressLabel.Text = '正在预处理训练集...';
                drawnow;

                obj.trainResults = obj.facePreprocessor.preprocessBatch(obj.trainPaths);

                nSuccess = sum([obj.trainResults.success]);
                obj.logger.log(sprintf('训练集预处理完成: %d/%d 成功', nSuccess, length(obj.trainResults)));

                obj.UI.tab2.progressLabel.Text = '正在预处理测试集...';
                drawnow;

                obj.testResults = obj.facePreprocessor.preprocessBatch(obj.testPaths);

                nSuccessT = sum([obj.testResults.success]);
                obj.logger.log(sprintf('测试集预处理完成: %d/%d 成功', nSuccessT, length(obj.testResults)));

                % 显示前后对比 (第一张训练图像)
                if ~isempty(obj.trainResults) && obj.trainResults(1).success
                    original = imread(obj.trainResults(1).imagePath);
                    imshow(original, 'Parent', obj.UI.tab2.beforeAxes);
                    title(obj.UI.tab2.beforeAxes, '处理前');

                    processed = obj.trainResults(1).processedImg;
                    imshow(processed, 'Parent', obj.UI.tab2.afterAxes);
                    title(obj.UI.tab2.afterAxes, '处理后');
                end

                obj.UI.tab2.progressLabel.Text = ...
                    sprintf('预处理完成: 训练 %d, 测试 %d', ...
                    length(obj.trainResults), length(obj.testResults));

                % 同时保存到 .mat (预计算数据矩阵)
                obj.logger.log('正在构建数据矩阵...');
                trainStack = obj.imgsToStack(obj.trainResults);
                testStack  = obj.imgsToStack(obj.testResults);
                obj.trainDataMatrix = obj.stackToMatrix(trainStack);
                obj.testDataMatrix  = obj.stackToMatrix(testStack);
                obj.logger.log('数据矩阵构建完成');

            catch ME
                uialert(obj.UI.fig, ME.message, '预处理错误');
                obj.logger.log(['预处理失败: ' ME.message]);
            end
        end

        function demoSelectImageCallback(obj)
            [file, path] = uigetfile( ...
                {'*.jpg;*.png;*.bmp;*.jpeg;*.tif', '图像文件'; '*.*', '所有文件'}, ...
                '选择一张人脸图像');
            if file == 0
                return;
            end

            try
                fullPath = fullfile(path, file);
                obj.demoOriginalImg = imread(fullPath);

                % 执行流水线
                [~, obj.demoStepRecords] = ...
                    obj.facePreprocessor.preprocessSingle(obj.demoOriginalImg);

                obj.demoStepIndex = 1;
                obj.showDemoStep();

                obj.logger.log(['演示图像已选择: ' fullPath]);

            catch ME
                uialert(obj.UI.fig, ME.message, '图像读取错误');
            end
        end

        function showDemoStep(obj)
            if obj.demoStepIndex < 1 || obj.demoStepIndex > size(obj.demoStepRecords, 1)
                return;
            end

            stepName = obj.demoStepRecords{obj.demoStepIndex, 1};
            stepImg  = obj.demoStepRecords{obj.demoStepIndex, 2};

            obj.UI.tab2.demoStepName.Text = stepName;
            obj.UI.tab2.demoStepInfo.Text = sprintf('%d / %d', ...
                obj.demoStepIndex, size(obj.demoStepRecords, 1));

            ax = obj.UI.tab2.demoAxes;
            ax.Visible = 'on';
            if size(stepImg, 3) == 1
                imshow(stepImg, [], 'Parent', ax);
            else
                imshow(stepImg, 'Parent', ax);
            end
        end

        function demoPrevCallback(obj)
            if obj.demoStepIndex > 1
                obj.demoStepIndex = obj.demoStepIndex - 1;
                obj.showDemoStep();
            end
        end

        function demoNextCallback(obj)
            if obj.demoStepIndex < size(obj.demoStepRecords, 1)
                obj.demoStepIndex = obj.demoStepIndex + 1;
                obj.showDemoStep();
            end
        end

        % =================================================================
        % 回调 — TAB 3 PCA特征提取
        % =================================================================
        function pcaModeChangedCallback(obj)
            mode = obj.UI.tab3.modeDrop.Value;
            switch mode
                case '固定K值'
                    obj.UI.tab3.kSlider.Visible = 'on';
                    obj.UI.tab3.varSlider.Visible = 'off';
                case '方差贡献率'
                    obj.UI.tab3.kSlider.Visible = 'off';
                    obj.UI.tab3.varSlider.Visible = 'on';
            end
        end

        function trainPCACallback(obj)
            if isempty(obj.trainDataMatrix)
                uialert(obj.UI.fig, '请先在"人脸预处理"中进行批量预处理', '错误');
                return;
            end

            try
                mode = obj.UI.tab3.modeDrop.Value;
                obj.logger.log(['训练PCA, 模式: ' mode]);

                switch mode
                    case '固定K值'
                        k = round(obj.UI.tab3.kSlider.Value);
                        obj.pcaExtractor.train(obj.trainDataMatrix, k, 'fixed');
                        obj.logger.log(sprintf('PCA训练完成: k=%d', k));

                    case '方差贡献率'
                        thresh = obj.UI.tab3.varSlider.Value / 100;
                        obj.pcaExtractor.train(obj.trainDataMatrix, thresh, 'variance');
                        obj.logger.log(sprintf('PCA训练完成: 阈值=%.1f%%, k=%d', ...
                            thresh * 100, obj.pcaExtractor.numComponents));
                end

                % ---- 显示平均脸 ----
                meanImg = obj.pcaExtractor.getMeanFace();
                imshow(meanImg, 'Parent', obj.UI.tab3.meanAxes);
                title(obj.UI.tab3.meanAxes, '平均脸');

                % ---- 显示特征脸网格 ----
                nShow = min(16, obj.pcaExtractor.numComponents);
                eigenFaces = obj.pcaExtractor.getEigenFaces(nShow);
                if ~isempty(eigenFaces)
                    try
                        tiledEigen = imtile(eigenFaces, 'GridSize', [4, 4]);
                        imshow(tiledEigen, 'Parent', obj.UI.tab3.eigenAxes);
                        title(obj.UI.tab3.eigenAxes, sprintf('特征脸 (前%d个)', nShow));
                    catch
                        % fallback
                        imshow(eigenFaces{1}, 'Parent', obj.UI.tab3.eigenAxes);
                    end
                end

                % ---- 方差贡献率曲线 ----
                [~, vratio, cratio] = obj.pcaExtractor.getVarianceProfile();
                ax = obj.UI.tab3.varAxes;
                cla(ax);
                nV = length(vratio);
                x = 1:nV;
                bar(ax, x, vratio, 'FaceColor', [0.3, 0.6, 0.9], 'EdgeColor', 'none');
                hold(ax, 'on');
                plot(ax, x, cratio, 'r-', 'LineWidth', 2);
                hold(ax, 'off');
                xlabel(ax, '主成分序号');
                ylabel(ax, '方差贡献率');
                legend(ax, {'单方差贡献率', '累计贡献率'}, 'Location', 'southeast');
                xlim(ax, [0.5, nV + 0.5]);
                grid(ax, 'on');

                % ---- 投影信息 ----
                k = obj.pcaExtractor.numComponents;
                cumVar = obj.pcaExtractor.cumulativeRatio(end) * 100;
                obj.UI.tab3.infoLabel.Text = sprintf( ...
                    '主成分数: %d  |  累计方差贡献率: %.2f%%  |  特征脸维度: %d x %d', ...
                    k, cumVar, obj.imgSize(1), obj.imgSize(2));

                % ---- 提取 PCA 特征 ----
                obj.pcaFeaturesTrain = obj.pcaExtractor.project(obj.trainDataMatrix);
                obj.pcaFeaturesTest  = obj.pcaExtractor.project(obj.testDataMatrix);

                % ---- 准备 SVM 用特征 (转置为 NxD) ----
                obj.svmTrainFeat = obj.pcaFeaturesTrain';
                obj.svmTestFeat  = obj.pcaFeaturesTest';

                obj.logger.log(sprintf('PCA投影完成: 训练特征 %d x %d', ...
                    size(obj.pcaFeaturesTrain, 1), size(obj.pcaFeaturesTrain, 2)));

            catch ME
                uialert(obj.UI.fig, ME.message, 'PCA训练错误');
                obj.logger.log(['PCA训练失败: ' ME.message]);
            end
        end

        % =================================================================
        % 回调 — TAB 4 SVM分类识别
        % =================================================================
        function trainSVMCallback(obj)
            if isempty(obj.svmTrainFeat)
                uialert(obj.UI.fig, '请先在"PCA特征提取"中训练PCA', '错误');
                return;
            end

            try
                kernel = obj.UI.tab4.kernelDrop.Value;
                Cval   = obj.UI.tab4.cEdit.Value;

                obj.logger.log(sprintf('训练SVM: 核=%s, C=%.4f', kernel, Cval));

                obj.svmClassifier.train(obj.svmTrainFeat, obj.trainLabelsNum, ...
                    kernel, Cval);

                obj.logger.log(sprintf('SVM训练完成: 耗时 %.2f秒', obj.svmClassifier.trainingTime));

            catch ME
                uialert(obj.UI.fig, ME.message, 'SVM训练错误');
                obj.logger.log(['SVM训练失败: ' ME.message]);
            end
        end

        function batchTestCallback(obj)
            if ~obj.svmClassifier.isTrained
                uialert(obj.UI.fig, '请先训练SVM模型', '错误');
                return;
            end

            try
                obj.logger.log('开始批量测试...');
                [accuracy, confMat, ~] = ...
                    obj.svmClassifier.evaluate(obj.svmTestFeat, obj.testLabelsNum);

                % 更新显示
                obj.UI.tab4.accuracyLabel.Text = sprintf('%.2f%%', accuracy * 100);
                obj.UI.tab4.testCountLabel.Text = num2str(sum(obj.testLabelsNum >= 0));
                nCorrect = round(accuracy * length(obj.testLabelsNum));
                obj.UI.tab4.correctLabel.Text = sprintf('%d / %d', nCorrect, length(obj.testLabelsNum));

                % 混淆矩阵
                ax = obj.UI.tab4.cmAxes;
                cla(ax);
                imagesc(ax, confMat);
                colormap(ax, 'parula');
                colorbar(ax);
                xlabel(ax, '预测类别');
                ylabel(ax, '真实类别');
                title(ax, sprintf('混淆矩阵 (准确率: %.2f%%)', accuracy * 100));
                axis(ax, 'square');

                % 如果类别数少, 显示数值
                if size(confMat, 1) <= 20
                    for i = 1:size(confMat, 1)
                        for j = 1:size(confMat, 2)
                            text(ax, j, i, num2str(confMat(i, j)), ...
                                'HorizontalAlignment', 'center', ...
                                'Color', 'white', 'FontSize', 8);
                        end
                    end
                end

                obj.logger.log(sprintf('批量测试完成: 准确率=%.2f%%', accuracy * 100));

            catch ME
                uialert(obj.UI.fig, ME.message, '测试错误');
                obj.logger.log(['批量测试失败: ' ME.message]);
            end
        end

        function selectImageCallback(obj)
            [file, path] = uigetfile( ...
                {'*.jpg;*.png;*.bmp;*.jpeg;*.tif', '图像文件'; '*.*', '所有文件'}, ...
                '选择待识别图像');
            if file == 0
                return;
            end
            obj.UI.tab4.singlePath = fullfile(path, file);

            % 显示选中图像
            try
                img = imread(obj.UI.tab4.singlePath);
                imshow(img, 'Parent', obj.UI.tab4.singleImageAxes);
                title(obj.UI.tab4.singleImageAxes, '选中的图像');
                obj.logger.log(['已选择: ' obj.UI.tab4.singlePath]);
            catch ME
                uialert(obj.UI.fig, ME.message, '图像读取错误');
            end
        end

        function recognizeSingleCallback(obj)
            if isempty(obj.UI.tab4.singlePath)
                uialert(obj.UI.fig, '请先选择一张图片', '错误');
                return;
            end
            if ~obj.svmClassifier.isTrained
                uialert(obj.UI.fig, 'SVM模型未训练', '错误');
                return;
            end

            try
                % 1. 读取
                img = imread(obj.UI.tab4.singlePath);

                % 2. 预处理
                [processed, ~] = obj.facePreprocessor.preprocessSingle(img);

                % 3. 向量化
                vec = double(processed(:));

                % 4. PCA投影
                pcaFeat = obj.pcaExtractor.project(vec);

                % 5. LDA投影(如果已训练且模式选择为PCA+LDA)
                useLDA = obj.UI.tab6.modeRadioPCALDA.Value && ...
                         ~isempty(obj.ldaExtractor.projectionMatrix);
                if useLDA
                    feat = obj.ldaExtractor.project(pcaFeat);
                else
                    feat = pcaFeat;
                end

                % 6. SVM预测
                [labelNum, confidence] = obj.svmClassifier.predict(feat');

                name = obj.labelToName(labelNum);
                obj.UI.tab4.resultLabel.Text = name;
                obj.UI.tab4.confidenceLabel.Text = sprintf('%.2f%%', confidence * 100);

                elapsed = 0; % simplified
                obj.UI.tab4.timeLabel.Text = sprintf('%.3f 秒', elapsed);

                obj.logger.log(sprintf('识别: %s (置信度=%.2f%%)', name, confidence * 100));

            catch ME
                uialert(obj.UI.fig, ME.message, '识别错误');
                obj.logger.log(['识别失败: ' ME.message]);
            end
        end

        function saveModelCallback(obj)
            if ~obj.svmClassifier.isTrained
                uialert(obj.UI.fig, '模型未训练', '错误');
                return;
            end
            [file, path] = uiputfile('*.mat', '保存SVM模型', 'svm_model.mat');
            if file == 0
                return;
            end
            try
                obj.svmClassifier.saveModel(fullfile(path, file));
                obj.logger.log(['模型已保存: ' fullfile(path, file)]);
            catch ME
                uialert(obj.UI.fig, ME.message, '保存错误');
            end
        end

        function loadModelCallback(obj)
            [file, path] = uigetfile('*.mat', '加载SVM模型');
            if file == 0
                return;
            end
            try
                obj.svmClassifier.loadModel(fullfile(path, file));
                obj.logger.log(['模型已加载: ' fullfile(path, file)]);
                % 更新UI显示
                info = obj.svmClassifier.getModelInfo();
                obj.UI.tab4.kernelDrop.Value = info.kernelType;
                obj.UI.tab4.cEdit.Value = info.boxConstraint;
            catch ME
                uialert(obj.UI.fig, ME.message, '加载错误');
            end
        end

        % =================================================================
        % 回调 — TAB 5 实时采集识别
        % =================================================================
        function cameraToggleCallback(obj)
            if obj.isCameraOn
                % 关闭
                obj.stopCamera();
            else
                % 打开
                try
                    obj.cam = webcam();
                    obj.isCameraOn = true;
                    obj.UI.tab5.camToggle.Text = '关闭摄像头';

                    % 启动定时器
                    obj.camTimer = timer( ...
                        'ExecutionMode', 'fixedRate', ...
                        'Period', 0.08, ...
                        'TimerFcn', @(h, e) obj.updateCameraPreview());
                    start(obj.camTimer);

                    obj.logger.log('摄像头已打开');

                catch ME
                    uialert(obj.UI.fig, ...
                        ['无法打开摄像头: ' ME.message newline ...
                         '请确保已安装 USB Webcam Support Package'], ...
                        '摄像头错误');
                end
            end
        end

        function stopCamera(obj)
            if ~isempty(obj.camTimer) && isvalid(obj.camTimer)
                stop(obj.camTimer);
                delete(obj.camTimer);
                obj.camTimer = [];
            end
            if ~isempty(obj.cam)
                clear obj.cam;
                obj.cam = [];
            end
            obj.isCameraOn = false;
            obj.UI.tab5.camToggle.Text = '打开摄像头';
            cla(obj.UI.tab5.camAxes);
            obj.logger.log('摄像头已关闭');
        end

        function updateCameraPreview(obj)
            if ~obj.isCameraOn || isempty(obj.cam)
                return;
            end
            try
                frame = snapshot(obj.cam);
                % 在 uifigure 的 uiaxes 中显示
                imshow(frame, 'Parent', obj.UI.tab5.camAxes);
                drawnow limitrate;
            catch
                % 摄像头可能断开
            end
        end

        function captureRecognizeCallback(obj)
            if ~obj.isCameraOn || isempty(obj.cam)
                uialert(obj.UI.fig, '请先打开摄像头', '错误');
                return;
            end
            if ~obj.svmClassifier.isTrained
                uialert(obj.UI.fig, '请先在SVM标签页训练模型', '错误');
                return;
            end

            try
                % 拍照
                frame = snapshot(obj.cam);
                tStart = tic;

                % 预处理
                [processed, stepRecords] = obj.facePreprocessor.preprocessSingle(frame);

                % 向量化 -> PCA -> SVM
                vec = double(processed(:));
                pcaFeat = obj.pcaExtractor.project(vec);

                % LDA (可选, 仅当已训练且选择PCA+LDA模式时启用)
                useLDA = obj.UI.tab6.modeRadioPCALDA.Value && ...
                         ~isempty(obj.ldaExtractor.projectionMatrix);
                if useLDA
                    feat = obj.ldaExtractor.project(pcaFeat);
                else
                    feat = pcaFeat;
                end

                [labelNum, confidence] = obj.svmClassifier.predict(feat');
                elapsed = toc(tStart);

                % 显示结果
                name = obj.labelToName(labelNum);
                obj.UI.tab5.nameLabel.Text = name;
                obj.UI.tab5.confLabel.Text = sprintf('%.2f%%', confidence * 100);
                obj.UI.tab5.timeLabel2.Text = sprintf('%.3f 秒', elapsed);

                % 显示预处理步骤缩略图
                axStep = obj.UI.tab5.stepThumbAxes;
                if ~isempty(stepRecords)
                    try
                        nSteps = size(stepRecords, 1);
                        showN = min(nSteps, 6);
                        imgs = cell(1, showN);
                        for i = 1:showN
                            si = stepRecords{i, 2};
                            if size(si, 3) == 3
                                si = rgb2gray(si);
                            end
                            imgs{i} = im2uint8(imresize(si, [48, 48]));
                        end
                        tiled = imtile(imgs, 'GridSize', [2, 3]);
                        imshow(tiled, 'Parent', axStep);
                    catch
                        % fallback
                    end
                end

                obj.logger.log(sprintf('摄像头识别: %s (%.2f%%, %.3fs)', ...
                    name, confidence * 100, elapsed));

            catch ME
                uialert(obj.UI.fig, ['识别失败: ' ME.message], '识别错误');
            end
        end

        % =================================================================
        % 回调 — TAB 6 创新模块 PCA+LDA
        % =================================================================
        function trainLDACallback(obj)
            if isempty(obj.pcaFeaturesTrain)
                uialert(obj.UI.fig, '请先在PCA标签页训练PCA并提取特征', '错误');
                return;
            end

            try
                obj.logger.log('开始训练LDA...');

                % LDA 训练
                obj.ldaExtractor.train(obj.pcaFeaturesTrain, obj.trainLabelsNum);

                % 提取 LDA 特征
                obj.ldaFeaturesTrain = obj.ldaExtractor.project(obj.pcaFeaturesTrain);
                obj.ldaFeaturesTest  = obj.ldaExtractor.project(obj.pcaFeaturesTest);

                obj.logger.log(sprintf('LDA训练完成: 特征维度 %d', ...
                    size(obj.ldaFeaturesTrain, 1)));

                % ---- 显示 Fisherface ----
                nFisher = min(16, obj.ldaExtractor.numComponents);
                if nFisher > 0
                    fisherImgs = obj.ldaExtractor.getFisherfaces( ...
                        obj.pcaExtractor.eigenVectors, obj.imgSize);
                    % 取前 nFisher 个显示
                    if size(fisherImgs, 3) >= nFisher
                        fisherCell = cell(1, nFisher);
                        for i = 1:nFisher
                            fisherCell{i} = fisherImgs(:, :, i);
                        end
                        try
                            tiledFisher = imtile(fisherCell, 'GridSize', [4, 4]);
                            imshow(tiledFisher, 'Parent', obj.UI.tab6.fisherAxes);
                            title(obj.UI.tab6.fisherAxes, ...
                                sprintf('Fisherface (前%d个)', nFisher));
                        catch
                            imshow(fisherImgs(:, :, 1), 'Parent', obj.UI.tab6.fisherAxes);
                        end
                    end
                end

                % ---- 散度矩阵热图 ----
                [~, Sb] = obj.ldaExtractor.getScatterMatrices();
                axS = obj.UI.tab6.scatterAxes;
                cla(axS);
                % 显示 Sb 热图 (通常更紧凑)
                imagesc(axS, log10(abs(Sb) + 1));
                colormap(axS, 'hot');
                colorbar(axS);
                title(axS, '类间散度矩阵 log(|Sb|+1)');
                axis(axS, 'square');

                % ---- 切换模式到 PCA+LDA ----
                obj.UI.tab6.modeRadioPCALDA.Value = true;

                % ---- 自动训练SVM with LDA features ----
                obj.svmTrainFeat = obj.ldaFeaturesTrain';
                obj.svmTestFeat  = obj.ldaFeaturesTest';
                obj.logger.log('正在使用LDA特征自动训练SVM...');
                obj.svmClassifier.train(obj.svmTrainFeat, obj.trainLabelsNum, ...
                    obj.svmClassifier.kernelType, obj.svmClassifier.boxConstraint);
                obj.logger.log(sprintf('LDA+SVM训练完成: 耗时 %.2f秒', obj.svmClassifier.trainingTime));

                obj.logger.log('LDA训练和可视化完成');

            catch ME
                uialert(obj.UI.fig, ME.message, 'LDA训练错误');
                obj.logger.log(['LDA训练失败: ' ME.message]);
            end
        end

        function compareModesCallback(obj)
            if isempty(obj.pcaFeaturesTrain) || isempty(obj.svmTrainFeat)
                uialert(obj.UI.fig, '请先在PCA标签页训练PCA', '错误');
                return;
            end

            try
                obj.logger.log('开始模式对比: PCA vs PCA+LDA');
                dlg = uiprogressdlg(obj.UI.fig, 'Title', '模式对比', ...
                    'Message', '正在训练和评估...', 'Indeterminate', 'on');

                % ---- PCA 模式 ----
                svmPCA = SVMClassifier();
                svmPCA.train(obj.svmTrainFeat, obj.trainLabelsNum, ...
                    obj.svmClassifier.kernelType, obj.svmClassifier.boxConstraint);
                [accPCA, ~, ~] = svmPCA.evaluate(obj.svmTestFeat, obj.testLabelsNum);

                % ---- PCA+LDA 模式 ----
                % 训练LDA
                ldaTemp = LDAExtractor(obj.nPeople);
                ldaTemp.train(obj.pcaFeaturesTrain, obj.trainLabelsNum);

                ldaTrainFeat = ldaTemp.project(obj.pcaFeaturesTrain)';
                ldaTestFeat  = ldaTemp.project(obj.pcaFeaturesTest)';

                svmLDA = SVMClassifier();
                svmLDA.train(ldaTrainFeat, obj.trainLabelsNum, ...
                    obj.svmClassifier.kernelType, obj.svmClassifier.boxConstraint);
                [accLDA, ~, ~] = svmLDA.evaluate(ldaTestFeat, obj.testLabelsNum);

                close(dlg);

                % ---- 更新显示 ----
                obj.UI.tab6.pcaAccLabel.Text = sprintf('%.2f%%', accPCA * 100);
                obj.UI.tab6.pcaLdaAccLabel.Text = sprintf('%.2f%%', accLDA * 100);
                improvement = (accLDA - accPCA) * 100;
                if improvement >= 0
                    obj.UI.tab6.improveLabel.Text = sprintf('+%.2f 百分点', improvement);
                    obj.UI.tab6.improveLabel.FontColor = [0, 0.6, 0];
                else
                    obj.UI.tab6.improveLabel.Text = sprintf('%.2f 百分点', improvement);
                    obj.UI.tab6.improveLabel.FontColor = [0.8, 0, 0];
                end

                % ---- 柱状图 ----
                axB = obj.UI.tab6.compAxes;
                cla(axB);
                b = bar(axB, [1, 2], [accPCA, accLDA] * 100);
                b.FaceColor = 'flat';
                b.CData(1, :) = [0.3, 0.6, 0.9];
                b.CData(2, :) = [0.9, 0.3, 0.3];
                set(axB, 'XTickLabel', {'PCA', 'PCA+LDA'});
                ylabel(axB, '准确率 (%)');
                ylim(axB, [0, 100]);
                grid(axB, 'on');
                title(axB, sprintf('精度对比 (提升: %+.2f%%)', improvement));

                % ---- 更新 FaceRecognizer 模式 (供后续使用) ----
                try
                    if obj.UI.tab6.modeRadioPCALDA.Value
                        obj.faceRecognizer.setMode('pca+lda');
                    else
                        obj.faceRecognizer.setMode('pca');
                    end
                catch
                    % ignore
                end

                obj.logger.log(sprintf('模式对比完成: PCA=%.2f%%, PCA+LDA=%.2f%%, 提升=%+.2f%%', ...
                    accPCA * 100, accLDA * 100, improvement));

            catch ME
                uialert(obj.UI.fig, ME.message, '对比错误');
                obj.logger.log(['模式对比失败: ' ME.message]);
            end
        end

        % =================================================================
        % 回调 — TAB 7 系统日志
        % =================================================================
        function clearLogCallback(obj)
            obj.logger.clear();
        end

        function exportLogCallback(obj)
            [file, path] = uiputfile('*.txt', '导出日志', 'system_log.txt');
            if file == 0
                return;
            end
            try
                obj.logger.saveToFile(fullfile(path, file));
                uialert(obj.UI.fig, ['日志已导出至: ' fullfile(path, file)], '导出成功');
            catch ME
                uialert(obj.UI.fig, ME.message, '导出错误');
            end
        end

        % =================================================================
        % 关闭回调
        % =================================================================
        function closeCallback(obj)
            % 清理摄像头
            if obj.isCameraOn
                obj.stopCamera();
            end
            % 清理定时器
            if ~isempty(obj.camTimer) && isvalid(obj.camTimer)
                stop(obj.camTimer);
                delete(obj.camTimer);
            end
            obj.logger.log('MainApp 关闭');
            delete(obj.UI.fig);
        end

    end % methods
end % classdef
