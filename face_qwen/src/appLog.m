function appLog(app, msg)
% APPLOG 记录日志信息到日志面板（带时间戳）
    timestamp = datestr(now, 'HH:MM:SS');
    newLine = sprintf('[%s] %s', timestamp, msg);
    currentText = get(app.h.log.txtLog, 'String');
    if isempty(currentText) || (ischar(currentText) && isempty(currentText))
        set(app.h.log.txtLog, 'String', {newLine});
    else
        set(app.h.log.txtLog, 'String', [currentText; {newLine}]);
    end
    % 滚动到底部
    drawnow;
    nLines = size(get(app.h.log.txtLog, 'String'), 1);
    set(app.h.log.txtLog, 'Value', nLines);
    drawnow limitrate;
end
