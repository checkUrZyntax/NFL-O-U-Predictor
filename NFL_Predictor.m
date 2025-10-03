%% --- NFL Over/Under Predictor with Metrics ---

% Load data
data = readtable('Updated NFL Outcomes 2025 (1-4) - Live Scoring.csv', ...
    'TextType','string','VariableNamingRule','preserve');

% --- Extract columns ---
weekNum    = data.Week;
homeScore  = data.("Home Score");
awayScore  = data.("Away Score");
ouLineRaw  = data.("O/U");
spread     = data.Spread;
gameWinner = data.("Game Winner");
gameLoser  = data.("Game Loser");
homeTeam   = data.Home;
awayTeam   = data.Away;

% Display names
if any(strcmp("Home Display Name", data.Properties.VariableNames))
    homeDisp = data.("Home Display Name");
else
    homeDisp = homeTeam;
end
if any(strcmp("Away Display Name", data.Properties.VariableNames))
    awayDisp = data.("Away Display Name");
else
    awayDisp = awayTeam;
end

% --- Make O/U numeric ---
if ~isnumeric(ouLineRaw)
    ouLine = str2double(ouLineRaw);
else
    ouLine = ouLineRaw;
end

% --- Clean Over column (force 0/1) ---
yAll = data.Over;
if ~isnumeric(yAll)
    yAll = str2double(string(yAll));
end
yAll(~ismember(yAll,[0,1])) = NaN;

%% --- Rolling averages (season-to-date) ---
n = height(data);
avgPtsFor_Home     = nan(n,1);
avgPtsFor_Away     = nan(n,1);
avgPtsAgainst_Home = nan(n,1);
avgPtsAgainst_Away = nan(n,1);

teams = unique([homeTeam; awayTeam]);

for i = 1:n
    wk = weekNum(i);
    ht = homeTeam(i);
    at = awayTeam(i);

    % Past games home
    pastHome = (weekNum < wk) & (homeTeam==ht | awayTeam==ht);
    if any(pastHome)
        ptsFor = [homeScore(homeTeam==ht & weekNum<wk); ...
                  awayScore(awayTeam==ht & weekNum<wk)];
        ptsAgainst = [awayScore(homeTeam==ht & weekNum<wk); ...
                      homeScore(awayTeam==ht & weekNum<wk)];
        avgPtsFor_Home(i)     = mean(ptsFor);
        avgPtsAgainst_Home(i) = mean(ptsAgainst);
    end

    % Past games away
    pastAway = (weekNum < wk) & (homeTeam==at | awayTeam==at);
    if any(pastAway)
        ptsFor = [homeScore(homeTeam==at & weekNum<wk); ...
                  awayScore(awayTeam==at & weekNum<wk)];
        ptsAgainst = [awayScore(homeTeam==at & weekNum<wk); ...
                      homeScore(awayTeam==at & weekNum<wk)];
        avgPtsFor_Away(i)     = mean(ptsFor);
        avgPtsAgainst_Away(i) = mean(ptsAgainst);
    end
end

%% --- Win% features ---
homeWinPct = zeros(n,1);
awayWinPct = zeros(n,1);
maxWeek = max(weekNum);

for w = 1:maxWeek
    for t = 1:numel(teams)
        tm = teams(t);
        past = (weekNum < w) & (homeTeam==tm | awayTeam==tm);
        if any(past)
            wins = sum(gameWinner(past)==tm);
            losses = sum(gameLoser(past)==tm);
            tot = wins + losses;
            wp = wins / max(tot,1);
        else
            wp = 0.5;
        end
        homeWinPct(weekNum==w & homeTeam==tm) = wp;
        awayWinPct(weekNum==w & awayTeam==tm) = wp;
    end
end

%% --- User input: test vs predict ---
isTest = input('Is this a test? (1 = yes, 0 = no): ');

if isTest
    testWeek = input('Enter the test week (e.g., 3): ');
    trainMask = weekNum < testWeek;
    testMask  = weekNum == testWeek;
else
    currentWeek = input('Enter the current NFL week (e.g., 5): ');
    trainMask = weekNum < currentWeek;
    testMask  = weekNum == currentWeek;
end

%% --- Training data ---
Xtrain = [ouLine(trainMask), spread(trainMask), ...
          avgPtsFor_Home(trainMask), avgPtsFor_Away(trainMask), ...
          avgPtsAgainst_Home(trainMask), avgPtsAgainst_Away(trainMask), ...
          homeWinPct(trainMask), awayWinPct(trainMask)];
ytrain = yAll(trainMask);

valid = all(~isnan(Xtrain),2) & (ytrain==0 | ytrain==1);
Xtrain = Xtrain(valid,:);
ytrain = ytrain(valid);

mdl = fitglm(Xtrain, ytrain, 'Distribution','binomial');

%% --- Test/Prediction ---
Xtest = [ouLine(testMask), spread(testMask), ...
         avgPtsFor_Home(testMask), avgPtsFor_Away(testMask), ...
         avgPtsAgainst_Home(testMask), avgPtsAgainst_Away(testMask), ...
         homeWinPct(testMask), awayWinPct(testMask)];
pOver = predict(mdl, Xtest);
predicted = pOver > 0.5;

%% --- Output ---
if isTest
    actual = yAll(testMask);
    acc = mean(predicted==actual,'omitnan');
    disp('--- TEST MODE RESULTS ---');
    disp(table(homeDisp(testMask), awayDisp(testMask), ouLine(testMask), ...
               actual, predicted, pOver, ...
        'VariableNames', {'Home','Away','OU_Line','ActualOver','PredictedOver','POverProb'}));
    fprintf('Model Accuracy (Week %d): %.2f%%\n', testWeek, 100*acc);

    % --- Confusion Matrix ---
    nanMask = ~isnan(actual);
    actClean = double(actual(nanMask));
    predClean = double(predicted(nanMask));
    confMat = confusionmat(actClean, predClean, 'Order',[0 1]);

    % Raw counts
    disp('Confusion Matrix (Counts):');
    disp(array2table(confMat, ...
        'VariableNames', {'Pred_Under','Pred_Over'}, ...
        'RowNames', {'Actual_Under','Actual_Over'}));

    % Row-normalized %
    rowSums = sum(confMat,2);
    confMatPct = confMat ./ max(rowSums,1) * 100;
    disp('Confusion Matrix (Row %):');
    disp(array2table(confMatPct, ...
        'VariableNames', {'Pred_Under','Pred_Over'}, ...
        'RowNames', {'Actual_Under','Actual_Over'}));

    % --- Precision, Recall, F1 ---
    TP = confMat(2,2); FP = confMat(1,2);
    FN = confMat(2,1); TN = confMat(1,1);

    precOver = TP / max(TP+FP,1);
    recOver  = TP / max(TP+FN,1);
    f1Over   = 2*(precOver*recOver)/max(precOver+recOver,1);

    precUnder = TN / max(TN+FN,1);
    recUnder  = TN / max(TN+FP,1);
    f1Under   = 2*(precUnder*recUnder)/max(precUnder+recUnder,1);

    metricsTbl = table([precUnder;precOver],[recUnder;recOver],[f1Under;f1Over], ...
        'VariableNames',{'Precision','Recall','F1'}, ...
        'RowNames',{'Under','Over'});
    disp('Classification Metrics:');
    disp(metricsTbl);

    % --- Cumulative Accuracy ---
    accs = [];
    for wk = 2:maxWeek
        trMask = weekNum < wk;
        teMask = weekNum == wk;
        if ~any(trMask) || ~any(teMask), continue; end
        Xtr = [ouLine(trMask), spread(trMask), ...
               avgPtsFor_Home(trMask), avgPtsFor_Away(trMask), ...
               avgPtsAgainst_Home(trMask), avgPtsAgainst_Away(trMask), ...
               homeWinPct(trMask), awayWinPct(trMask)];
        ytr = yAll(trMask);
        validTr = all(~isnan(Xtr),2) & (ytr==0 | ytr==1);
        if ~any(validTr), continue; end
        mdlTmp = fitglm(Xtr(validTr,:), ytr(validTr), 'Distribution','binomial');

        Xte = [ouLine(teMask), spread(teMask), ...
               avgPtsFor_Home(teMask), avgPtsFor_Away(teMask), ...
               avgPtsAgainst_Home(teMask), avgPtsAgainst_Away(teMask), ...
               homeWinPct(teMask), awayWinPct(teMask)];
        yte = yAll(teMask);
        preds = predict(mdlTmp, Xte) > 0.5;
        accs(end+1) = mean(preds==yte,'omitnan'); 
    end
    fprintf('Cumulative Accuracy (Weeks 2-%d): %.2f%%\n', maxWeek, 100*mean(accs,'omitnan'));

else
    disp('--- PREDICTION MODE RESULTS ---');
    disp(table(homeDisp(testMask), awayDisp(testMask), ouLine(testMask), ...
               predicted, pOver, ...
        'VariableNames', {'Home','Away','OU_Line','PredictedOver','POverProb'}));
end
