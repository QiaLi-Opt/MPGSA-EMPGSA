clc; clear; close all;
warning('off', 'all');
% add the path 
addpath ./misc
addpath ./SSN_subproblem
addpath ./matrix_produce
addpath ./algo_IO
addpath ./algorithm
addpath ./algo_IO/dc_KyFan/
addpath ./toolbox/manopt/manopt/tools/
addpath ./toolbox/manopt/manopt/manifolds/stiefel/
addpath ./libsvm-3.33/matlab/
addpath ./algorithm/dc_KyFan/

train_n1 = 250;
train_n2 = 250;
train_n3 = 250;
train_n4 = 250;
test_n1 = 500;
test_n2 = 500;
test_n3 = 500;
test_n4 = 500;
n = 500;
p = 3;
mu = 49.5;
K = 50;
t = 0.003;
eta = 1e-7;
N = 1;
N = 50;

accuracy_MPGSA_dcKFan = NaN(N, 1);
accuracy_MPGSA_dcKFan_max = NaN(N, 1);


% Preserve raw solver metrics; success masks control means and SVM use.
MPGSA_dcKFan.success = false(N,1);
MPGSA_dcKFan.svm_ready = false(N,1);
MPGSA_dcKFan.classified = false(N,1);
MPGSA_dcKFan_max.success = false(N,1);
MPGSA_dcKFan_max.svm_ready = false(N,1);
MPGSA_dcKFan_max.classified = false(N,1);

for trial_id = 1:N
    disp(trial_id);
    %设置标签
    train_label = ones(train_n1 + train_n2 + train_n3 + train_n4, 1);
    train_label(train_n1 + 1 :  train_n1 + train_n2) = 2;
    train_label(train_n1 + train_n2 + 1 :  train_n1 + train_n2 + train_n3) = 3;
    train_label(train_n1 + train_n2 + train_n3 + 1 :  end) = 4;

    test_label = ones(test_n1 + test_n2 + test_n3 + test_n4, 1);
    test_label(test_n1 + 1 :  test_n1 + test_n2) = 2;
    test_label(test_n1 + test_n2 + 1 :  test_n1 + test_n2 + test_n3) = 3;
    test_label(test_n1 + test_n2 + test_n3 + 1 :  end) = 4;

    %生成4类数据
    para.n1 = train_n1 + test_n1;
    para.n2 = train_n2 + test_n2;
    para.n3 = train_n3 + test_n3;
    para.n4 = train_n4 + test_n4;

    para.n = n;
    para.id = trial_id;
    data_matrix = produce_fourclasses(para);
    train_class1 = data_matrix.class1(1: train_n1, :);
    train_class2 = data_matrix.class2(1: train_n2, :);
    train_class3 = data_matrix.class3(1: train_n3, :);
    train_class4 = data_matrix.class4(1: train_n4, :);

    test_class1 = data_matrix.class1(train_n1 + 1: end, :);
    test_class2 = data_matrix.class2(train_n2 + 1: end, :);
    test_class3 = data_matrix.class3(train_n3 + 1: end, :);
    test_class4 = data_matrix.class4(train_n4 + 1: end, :);

    % 生成随机索引并打乱训练数据
    train_data = [train_class1; train_class2; train_class3; train_class4];
    idx = randperm(train_n1 + train_n2 + train_n3 + train_n4);
    train_data_shuffled = train_data(idx, :);
    train_label_shuffled = train_label(idx);

    test_data = [test_class1; test_class2; test_class3; test_class4];

    % 求出矩阵X
    produce_problem_MPGSA_dcKFan = problem_4_classification(train_class1, train_class2, train_class3, train_class4, p, mu, false);
    produce_problem_MPGSA_dcKFan_max = produce_problem_MPGSA_dcKFan;

    % Apply the symmetric square root of A using its nonzero eigenpairs.
    [Q,d] = eig(produce_problem_MPGSA_dcKFan.A,'vector');
    eig_tol = n * eps(max(abs(d)));
    if any(d < -eig_tol)
        error('Experiment3:NonPSD', 'The between-class matrix A must be positive semidefinite.');
    end
    Q = Q(:,d > eig_tol);
    weighted_Q = Q .* sqrt(d(d > eig_tol))';
    Ahalf = @(Y) weighted_Q * (Q' * Y);

    fid = 1;
    fprintf(fid,'---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
    fprintf(fid,' Alg      *********     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ******* SSN_num ********** ||V||_F *** SSN_inexact_num *** lines_inexact_num\n');

    MPGSA_dcKFan_option = set_option(produce_problem_MPGSA_dcKFan, 'MPGSA_dcKFan');
    MPGSA_dcKFan_max_option = set_option(produce_problem_MPGSA_dcKFan_max, 'MPGSA_dcKFan_max');
    MPGSA_dcKFan_option.K = K;
    MPGSA_dcKFan_max_option.K = K;
    MPGSA_dcKFan_option.Ahalf = Ahalf;
    MPGSA_dcKFan_max_option.Ahalf = Ahalf;
    MPGSA_dcKFan_option.t = t;
    MPGSA_dcKFan_max_option.t = t;
    MPGSA_dcKFan_max_option.eta = eta;

    [MPGSA_dcKFan_output, flag_succ.MPGSA_dcKFan] = algo_MPGSA_dcKFan_nonsmooth(MPGSA_dcKFan_option);
    [MPGSA_dcKFan_max_output, flag_succ.MPGSA_dcKFan_max] = algo_MPGSA_dcKFan_max_nonsmooth(MPGSA_dcKFan_max_option);

    MPGSA_dcKFan.F(trial_id) = MPGSA_dcKFan_output.fval;   MPGSA_dcKFan.iter(trial_id) = MPGSA_dcKFan_output.iter;
    MPGSA_dcKFan.times(trial_id) = MPGSA_dcKFan_output.time;   MPGSA_dcKFan.sparse(trial_id) = MPGSA_dcKFan_output.spar;
    MPGSA_dcKFan.flag(trial_id) = flag_succ.MPGSA_dcKFan;
    [MPGSA_dcKFan.success(trial_id), MPGSA_dcKFan.stop_reason{trial_id}] = ...
        experiment_solver_status(MPGSA_dcKFan_output, flag_succ.MPGSA_dcKFan, [n,p]);
    MPGSA_dcKFan.classification_reason{trial_id} = MPGSA_dcKFan.stop_reason{trial_id};
    MPGSA_dcKFan_X = [];
    if isfield(MPGSA_dcKFan_output, 'X')
        MPGSA_dcKFan_X = MPGSA_dcKFan_output.X;
    end
    if ~MPGSA_dcKFan.success(trial_id)
        fprintf(fid, 'MPGSA_dcKFan trial %d excluded: %s.\n', ...
            trial_id, MPGSA_dcKFan.stop_reason{trial_id});
    end

    MPGSA_dcKFan_max.F(trial_id) = MPGSA_dcKFan_max_output.fval;   MPGSA_dcKFan_max.iter(trial_id) = MPGSA_dcKFan_max_output.iter;
    MPGSA_dcKFan_max.times(trial_id) = MPGSA_dcKFan_max_output.time;   MPGSA_dcKFan_max.sparse(trial_id) = MPGSA_dcKFan_max_output.spar;
    MPGSA_dcKFan_max.flag(trial_id) = flag_succ.MPGSA_dcKFan_max;
    [MPGSA_dcKFan_max.success(trial_id), MPGSA_dcKFan_max.stop_reason{trial_id}] = ...
        experiment_solver_status(MPGSA_dcKFan_max_output, flag_succ.MPGSA_dcKFan_max, [n,p]);
    MPGSA_dcKFan_max.classification_reason{trial_id} = MPGSA_dcKFan_max.stop_reason{trial_id};
    MPGSA_dcKFan_max_X = [];
    if isfield(MPGSA_dcKFan_max_output, 'X')
        MPGSA_dcKFan_max_X = MPGSA_dcKFan_max_output.X;
    end
    if ~MPGSA_dcKFan_max.success(trial_id)
        fprintf(fid, 'MPGSA_dcKFan_max trial %d excluded: %s.\n', ...
            trial_id, MPGSA_dcKFan_max.stop_reason{trial_id});
    end

    %给数据集降维
    if MPGSA_dcKFan.success(trial_id)
        train_data_MPGSA_dcKFan_shuffled = train_data_shuffled * MPGSA_dcKFan_X;
        test_data_MPGSA_dcKFan = test_data * MPGSA_dcKFan_X;
        MPGSA_dcKFan.svm_ready(trial_id) = ...
            all(isfinite(train_data_MPGSA_dcKFan_shuffled(:))) && all(isfinite(test_data_MPGSA_dcKFan(:)));
        if ~MPGSA_dcKFan.svm_ready(trial_id)
            MPGSA_dcKFan.classification_reason{trial_id} = 'nonfinite_projection';
            fprintf(fid, 'MPGSA_dcKFan trial %d SVM skipped: nonfinite projection.\n', trial_id);
        end
    end
    if MPGSA_dcKFan_max.success(trial_id)
        train_data_MPGSA_dcKFan_max_shuffled = train_data_shuffled * MPGSA_dcKFan_max_X;
        test_data_MPGSA_dcKFan_max = test_data * MPGSA_dcKFan_max_X;
        MPGSA_dcKFan_max.svm_ready(trial_id) = ...
            all(isfinite(train_data_MPGSA_dcKFan_max_shuffled(:))) && all(isfinite(test_data_MPGSA_dcKFan_max(:)));
        if ~MPGSA_dcKFan_max.svm_ready(trial_id)
            MPGSA_dcKFan_max.classification_reason{trial_id} = 'nonfinite_projection';
            fprintf(fid, 'MPGSA_dcKFan_max trial %d SVM skipped: nonfinite projection.\n', trial_id);
        end
    end

    %SVM
    % 训练模型
    if MPGSA_dcKFan.svm_ready(trial_id)
        model_MPGSA_dcKFan = svmtrain(train_label_shuffled, train_data_MPGSA_dcKFan_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    end
    if MPGSA_dcKFan_max.svm_ready(trial_id)
        model_MPGSA_dcKFan_max = svmtrain(train_label_shuffled, train_data_MPGSA_dcKFan_max_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    end

    % 测试模型并直接获取准确率

    if MPGSA_dcKFan.svm_ready(trial_id)
        [~, accuracy_MPGSA_dcKFan1, ~] = svmpredict(test_label, test_data_MPGSA_dcKFan, model_MPGSA_dcKFan, '-b 1 -q');
    end
    if MPGSA_dcKFan_max.svm_ready(trial_id)
        [~, accuracy_MPGSA_dcKFan_max1, ~] = svmpredict(test_label, test_data_MPGSA_dcKFan_max, model_MPGSA_dcKFan_max, '-b 1 -q');
    end

    % 保存准确率到指定索引
    if MPGSA_dcKFan.svm_ready(trial_id)
        accuracy_MPGSA_dcKFan(trial_id) = accuracy_MPGSA_dcKFan1(1);
        MPGSA_dcKFan.classified(trial_id) = isfinite(accuracy_MPGSA_dcKFan(trial_id));
        if MPGSA_dcKFan.classified(trial_id)
            MPGSA_dcKFan.classification_reason{trial_id} = 'classified';
        else
            MPGSA_dcKFan.classification_reason{trial_id} = 'nonfinite_accuracy';
        end
    end
    if MPGSA_dcKFan_max.svm_ready(trial_id)
        accuracy_MPGSA_dcKFan_max(trial_id) = accuracy_MPGSA_dcKFan_max1(1);
        MPGSA_dcKFan_max.classified(trial_id) = isfinite(accuracy_MPGSA_dcKFan_max(trial_id));
        if MPGSA_dcKFan_max.classified(trial_id)
            MPGSA_dcKFan_max.classification_reason{trial_id} = 'classified';
        else
            MPGSA_dcKFan_max.classification_reason{trial_id} = 'nonfinite_accuracy';
        end
    end

end
fprintf(1, 'MPGSA means include successful runs only; no successful runs gives NaN.\n');
fprintf(1, 'MPGSA_dcKFan convergence successes: %d/%d; failures: %d; valid SVM accuracies: %d/%d.\n', ...
    sum(MPGSA_dcKFan.success), N, sum(~MPGSA_dcKFan.success), sum(MPGSA_dcKFan.classified), N);
fprintf(1, 'MPGSA_dcKFan_max convergence successes: %d/%d; failures: %d; valid SVM accuracies: %d/%d.\n', ...
    sum(MPGSA_dcKFan_max.success), N, sum(~MPGSA_dcKFan_max.success), sum(MPGSA_dcKFan_max.classified), N);

average_accuracy_MPGSA_dcKFan = experiment_success_mean(accuracy_MPGSA_dcKFan, MPGSA_dcKFan.success & MPGSA_dcKFan.classified)
average_accuracy_MPGSA_dcKFan_max = experiment_success_mean(accuracy_MPGSA_dcKFan_max, MPGSA_dcKFan_max.success & MPGSA_dcKFan_max.classified)

id_n = 1;
% iter
iter.MPGSA_dcKFan(id_n) = experiment_success_mean(MPGSA_dcKFan.iter, MPGSA_dcKFan.success);
iter.MPGSA_dcKFan_max(id_n) = experiment_success_mean(MPGSA_dcKFan_max.iter, MPGSA_dcKFan_max.success);

% fval
Fval.MPGSA_dcKFan(id_n) = experiment_success_mean(MPGSA_dcKFan.F, MPGSA_dcKFan.success);
Fval.MPGSA_dcKFan_max(id_n) = experiment_success_mean(MPGSA_dcKFan_max.F, MPGSA_dcKFan_max.success);


% time
time.MPGSA_dcKFan(id_n) = experiment_success_mean(MPGSA_dcKFan.times, MPGSA_dcKFan.success);
time.MPGSA_dcKFan_max(id_n) = experiment_success_mean(MPGSA_dcKFan_max.times, MPGSA_dcKFan_max.success);



% sparsity
sparsity.MPGSA_dcKFan(id_n) = experiment_success_mean(MPGSA_dcKFan.sparse, MPGSA_dcKFan.success);
sparsity.MPGSA_dcKFan_max(id_n) = experiment_success_mean(MPGSA_dcKFan_max.sparse, MPGSA_dcKFan_max.success);

%% print out the average result
fid = 1;

fprintf(fid,'---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
fprintf(fid,' Alg      *********     Iter ************  Fval ********** Cputime ****** Sparsity ***********\n');
print_format = 'MPGSA_dcKFan:        %5.3f          %5.6e          %5.4f         %5.6f          \n';
fprintf(fid,print_format, iter.MPGSA_dcKFan(id_n), Fval.MPGSA_dcKFan(id_n), time.MPGSA_dcKFan(id_n),sparsity.MPGSA_dcKFan(id_n));
print_format = 'MPGSA_dcKFan_max:    %5.3f          %5.6e          %5.4f         %5.6f            \n';
fprintf(fid,print_format, iter.MPGSA_dcKFan_max(id_n), Fval.MPGSA_dcKFan_max(id_n), time.MPGSA_dcKFan_max(id_n),sparsity.MPGSA_dcKFan_max(id_n));
