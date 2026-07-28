classdef LoggerSingleton < handle
    %LoggerSingleton Singleton logging utility using persistent variable pattern.
    %
    %   Provides global logging with timestamps, live display via uitextarea,
    %   and file export.
    %
    %   Usage:
    %       logger = LoggerSingleton.getInstance();
    %       logger.log('processing started');
    %       txt = logger.getLogText();
    %       logger.saveToFile('log.txt');
    %       logger.clear();

    properties (Access = private)
        logs cell = {}
        textAreaHandle = []
    end

    methods (Access = private)
        function obj = LoggerSingleton()
            % Private constructor forces use of getInstance().
        end
    end

    methods (Static)
        function singleObj = getInstance()
            %getInstance Return the singleton instance.
            %
            %   obj = LoggerSingleton.getInstance()
            %
            %   The instance is held in a persistent variable and created
            %   once.  On 'clear all' or deletion the next call rebuilds it.
            persistent instance
            if isempty(instance) || ~isvalid(instance)
                instance = LoggerSingleton();
            end
            singleObj = instance;
        end
    end

    methods
        function log(obj, msg)
            %log Add a timestamped entry to the log.
            %
            %   log(msg)
            %
            %   msg  Char vector or string scalar.
            if isstring(msg)
                msg = char(msg);
            end
            entry = sprintf('[%s] %s', datestr(now, 'yyyy-mm-dd HH:MM:SS.FFF'), msg);
            obj.logs{end + 1, 1} = entry;

            if ~isempty(obj.textAreaHandle) && ishandle(obj.textAreaHandle) && isvalid(obj.textAreaHandle)
                current = obj.textAreaHandle.Value;
                obj.textAreaHandle.Value = [current; {entry}];
                scroll(obj.textAreaHandle, 'bottom');
            end
        end

        function clear(obj)
            %clear Remove all log entries and clear attached text area (if any).
            obj.logs = cell(0, 1);
            if ~isempty(obj.textAreaHandle) && ishandle(obj.textAreaHandle) && isvalid(obj.textAreaHandle)
                obj.textAreaHandle.Value = cell(0, 1);
            end
        end

        function logsOut = getLogs(obj)
            %getLogs Return the log entries as an N-by-1 cell array of char vectors.
            logsOut = obj.logs;
        end

        function text = getLogText(obj)
            %getLogText Return all log entries joined by newline as a single char vector.
            %
            %   Returns empty char '' when no entries exist.
            if isempty(obj.logs)
                text = '';
            else
                text = strjoin(obj.logs, newline);
            end
        end

        function attachTextArea(obj, handle)
            %attachTextArea Attach a uitextarea for live log display.
            %
            %   attachTextArea(handle)
            %
            %   The text area is updated automatically on each log() call.
            %   Its existing contents are replaced with the current logs
            %   (can be empty if no logs exist yet).
            obj.textAreaHandle = handle;
            if ishandle(handle) && isvalid(handle)
                if isempty(obj.logs)
                    obj.textAreaHandle.Value = cell(0, 1);
                else
                    obj.textAreaHandle.Value = obj.logs;
                end
            end
        end

        function saveToFile(obj, filePath)
            %saveToFile Write all log entries to a text file, one per line.
            %
            %   saveToFile(filePath)
            %
            %   filePath  Char vector or string scalar.  Throws an error if
            %            the file cannot be opened.
            if isstring(filePath)
                filePath = char(filePath);
            end
            fid = fopen(filePath, 'w');
            if fid == -1
                error('LoggerSingleton:FileOpenError', ...
                    'Cannot open file for writing: %s', filePath);
            end
            for i = 1:numel(obj.logs)
                fprintf(fid, '%s\n', obj.logs{i});
            end
            fclose(fid);
        end
    end
end
