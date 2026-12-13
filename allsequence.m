[sequences, pairs] = generate_complex_golay_orbits(10);

function [uniqueSequences, uniquePairs] = generate_complex_golay_orbits(seqLen)
% GENERATE_COMPLEX_GOLAY_ORBITS generates equivalent complex Golay
% sequences and ordered sequence pairs from a log file.
%
% Syntax:
%   [uniqueSequences, uniquePairs] = generate_complex_golay_orbits(seqLen)
%
% Input:
%   seqLen - Positive integer specifying the sequence length.
%
% Input file:
%   cgolay_n_<seqLen>.log
%
% Output files:
%   complex_golay_sequence_<seqLen>.txt
%   complex_golay_pairs_<seqLen>.txt
%
% Sequence encoding:
%   0 represents  1
%   1 represents  i
%   2 represents -1
%   3 represents -i
%
% For each input record, the program generates:
%   16 structural transformations
%   4 choices for scaling A
%   4 choices for scaling B
%   4 choices for positional scaling
%
% Therefore, 16 * 4 * 4 * 4 = 1024 ordered sequence pairs are
% generated from each input record before deduplication.
%
% uniqueSequences is an N-by-1 cell array containing all globally unique
% individual sequences.
%
% uniquePairs is an M-by-2 cell array containing all globally unique
% ordered sequence pairs. The first column contains A and the second
% column contains B.

%% Validate the input

if nargin == 0 || isempty(seqLen)
    seqLen = input('Enter the sequence length: ');
end

seqLen = double(seqLen);

if ~isscalar(seqLen) || ~isfinite(seqLen) || ...
        seqLen <= 0 || floor(seqLen) ~= seqLen
    error('seqLen must be a positive integer.');
end

%% Read the input file

inputFile = sprintf('cgolay_n_%d.log', seqLen);

if ~isfile(inputFile)
    error( ...
        'Input file "%s" was not found in the current working directory.', ...
        inputFile);
end

fprintf('Reading input file: %s\n', inputFile);

fileText = fileread(inputFile);

% Support Windows, Linux, and macOS line endings.
lines = regexp(fileText, '\r\n|\n|\r', 'split');

% Each record has the following structure:
%   cntgood: number
%   xz: binary sequence
%   xq: binary sequence
%   yz: binary sequence
%   yq: binary sequence
%
% records{k} = {cntgood, xz, xq, yz, yq}
records = cell(1, 0);
fieldNames = {'xz', 'xq', 'yz', 'yq'};

lineIndex = 1;

while lineIndex <= numel(lines)
    currentLine = strtrim(lines{lineIndex});

    cntToken = regexp( ...
        currentLine, ...
        '^cntgood:\s*(\d+)\s*$', ...
        'tokens', ...
        'once');

    if isempty(cntToken)
        lineIndex = lineIndex + 1;
        continue;
    end

    if lineIndex + 4 > numel(lines)
        error( ...
            ['The data block beginning at line %d with cntgood=%s ' ...
             'does not contain four complete data lines.'], ...
            lineIndex, cntToken{1});
    end

    record = cell(1, 5);
    record{1} = cntToken{1};

    for fieldIndex = 1:4
        dataLineIndex = lineIndex + fieldIndex;
        dataLine = strtrim(lines{dataLineIndex});

        pattern = sprintf( ...
            '^%s:\\s*([01]{%d})\\s*$', ...
            fieldNames{fieldIndex}, seqLen);

        sequenceToken = regexp( ...
            dataLine, ...
            pattern, ...
            'tokens', ...
            'once');

        if isempty(sequenceToken)
            error( ...
                ['Invalid data at line %d in the block with cntgood=%s. ' ...
                 'Expected "%s:" followed by exactly %d binary digits.'], ...
                dataLineIndex, ...
                cntToken{1}, ...
                fieldNames{fieldIndex}, ...
                seqLen);
        end

        record{fieldIndex + 1} = sequenceToken{1};
    end

    records{end + 1} = record; %#ok<AGROW>

    % Continue after cntgood and its four associated data lines.
    lineIndex = lineIndex + 5;
end

recordCount = numel(records);

fprintf('Found %d valid data blocks.\n', recordCount);

if recordCount == 0
    error( ...
        ['No valid data blocks were found in "%s". ' ...
         'Check the input file format.'], ...
        inputFile);
end

%% Initialize the global deduplication containers

% The keys are strings containing digits from 0 to 3.
sequenceMap = containers.Map( ...
    'KeyType', 'char', ...
    'ValueType', 'logical');

% An ordered pair is stored as "A|B".
pairMap = containers.Map( ...
    'KeyType', 'char', ...
    'ValueType', 'logical');

uniqueSequences = cell(0, 1);
uniquePairs = cell(0, 2);

% MATLAB indices begin at 1, but the positional exponent begins at 0.
positions = 0:(seqLen - 1);

transformationsPerRecord = 16 * 4 * 4 * 4;
totalGeneratedPairs = recordCount * transformationsPerRecord;
processedPairCount = 0;

fprintf( ...
    'Generating up to %d ordered pairs before deduplication.\n', ...
    totalGeneratedPairs);

%% Process every input record

for recordIndex = 1:recordCount
    record = records{recordIndex};

    cntgood = str2double(record{1});

    xz = record{2};
    xq = record{3};
    yz = record{4};
    yq = record{5};

    % Convert binary characters to numerical bits.
    xzBits = double(xz) - double('0');
    xqBits = double(xq) - double('0');
    yzBits = double(yz) - double('0');
    yqBits = double(yq) - double('0');

    % Convert each pair of bits to the modulo-4 representation:
    %
    %   (xz, xq) = (0, 0) -> 0 ->  1
    %   (xz, xq) = (0, 1) -> 2 -> -1
    %   (xz, xq) = (1, 0) -> 1 ->  i
    %   (xz, xq) = (1, 1) -> 3 -> -i
    %
    % The same conversion is applied to yz and yq.
    originalA = mod(xzBits + 2 .* xqBits, 4);
    originalB = mod(yzBits + 2 .* yqBits, 4);

    % Four optional structural transformations produce 2^4 = 16
    % combinations:
    %
    %   bit 1: conjugate reverse A
    %   bit 2: conjugate reverse B
    %   bit 3: swap A and B
    %   bit 4: reverse both A and B
    %
    % The transformations are applied in the order listed above.
    for transformMask = 0:15
        transformedA = originalA;
        transformedB = originalB;

        % Conjugate reverse A.
        %
        % Reversal is implemented by fliplr.
        % Conjugation of i^k is represented by -k modulo 4.
        if bitget(transformMask, 1)
            transformedA = mod(-fliplr(transformedA), 4);
        end

        % Conjugate reverse B.
        if bitget(transformMask, 2)
            transformedB = mod(-fliplr(transformedB), 4);
        end

        % Swap A and B.
        if bitget(transformMask, 3)
            temporarySequence = transformedA;
            transformedA = transformedB;
            transformedB = temporarySequence;
        end

        % Reverse both A and B.
        if bitget(transformMask, 4)
            transformedA = fliplr(transformedA);
            transformedB = fliplr(transformedB);
        end

        % scaleA represents multiplication of A by i^scaleA.
        % scaleB represents multiplication of B by i^scaleB.
        for scaleA = 0:3
            for scaleB = 0:3

                % positionalScale represents multiplication of position j
                % in both sequences by i^(positionalScale*j), where
                % j = 0, 1, ..., seqLen-1.
                for positionalScale = 0:3
                    positionTerm = positionalScale .* positions;

                    generatedA = mod( ...
                        transformedA + scaleA + positionTerm, 4);

                    generatedB = mod( ...
                        transformedB + scaleB + positionTerm, 4);

                    % Convert the numerical vectors to strings containing
                    % only the characters 0, 1, 2, and 3.
                    sequenceAKey = char( ...
                        generatedA + double('0'));

                    sequenceBKey = char( ...
                        generatedB + double('0'));

                    % Store A if it has not appeared before.
                    if ~isKey(sequenceMap, sequenceAKey)
                        sequenceMap(sequenceAKey) = true;

                        uniqueSequences{end + 1, 1} = ...
                            sequenceAKey; %#ok<AGROW>
                    end

                    % Store B if it has not appeared before.
                    if ~isKey(sequenceMap, sequenceBKey)
                        sequenceMap(sequenceBKey) = true;

                        uniqueSequences{end + 1, 1} = ...
                            sequenceBKey; %#ok<AGROW>
                    end

                    % Store the ordered pair if it has not appeared before.
                    %
                    % The separator cannot appear in a sequence because
                    % sequence strings contain only digits from 0 to 3.
                    pairKey = [sequenceAKey, '|', sequenceBKey];

                    if ~isKey(pairMap, pairKey)
                        pairMap(pairKey) = true;

                        uniquePairs(end + 1, :) = { ...
                            sequenceAKey, sequenceBKey}; %#ok<AGROW>
                    end

                    processedPairCount = processedPairCount + 1;
                end
            end
        end
    end

    % Print periodic progress information.
    if mod(recordIndex, 100) == 0 || recordIndex == recordCount
        fprintf( ...
            ['Processed %d of %d data blocks; ' ...
             'current cntgood=%d; unique pairs=%d.\n'], ...
            recordIndex, ...
            recordCount, ...
            cntgood, ...
            size(uniquePairs, 1));
    end
end

%% Write the unique individual sequences

sequenceOutputFile = sprintf( ...
    'complex_golay_sequence_%d.txt', ...
    seqLen);

sequenceFileID = fopen(sequenceOutputFile, 'w');

if sequenceFileID == -1
    error( ...
        'Unable to create output file "%s".', ...
        sequenceOutputFile);
end

sequenceFileCleanup = onCleanup( ...
    @() fclose(sequenceFileID));

for sequenceIndex = 1:numel(uniqueSequences)
    fprintf( ...
        sequenceFileID, ...
        '%s\n', ...
        uniqueSequences{sequenceIndex});
end

clear sequenceFileCleanup;

%% Write the unique ordered sequence pairs

pairOutputFile = sprintf( ...
    'complex_golay_pairs_%d.txt', ...
    seqLen);

pairFileID = fopen(pairOutputFile, 'w');

if pairFileID == -1
    error( ...
        'Unable to create output file "%s".', ...
        pairOutputFile);
end

pairFileCleanup = onCleanup( ...
    @() fclose(pairFileID));

% Each line contains sequence A, a tab, and sequence B.
for pairIndex = 1:size(uniquePairs, 1)
    fprintf( ...
        pairFileID, ...
        '%s\t%s\n', ...
        uniquePairs{pairIndex, 1}, ...
        uniquePairs{pairIndex, 2});
end

clear pairFileCleanup;

%% Print the final statistics

fprintf('\nProcessing completed.\n');
fprintf('Input file: %s\n', inputFile);
fprintf('Input data blocks: %d\n', recordCount);
fprintf( ...
    'Transformations per data block: %d\n', ...
    transformationsPerRecord);
fprintf( ...
    'Generated ordered pairs before deduplication: %d\n', ...
    processedPairCount);
fprintf( ...
    'Unique individual sequences: %d\n', ...
    numel(uniqueSequences));
fprintf( ...
    'Unique ordered sequence pairs: %d\n', ...
    size(uniquePairs, 1));
fprintf( ...
    'Individual sequence file: %s\n', ...
    sequenceOutputFile);
fprintf( ...
    'Ordered sequence-pair file: %s\n', ...
    pairOutputFile);

end