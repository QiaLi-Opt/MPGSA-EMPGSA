clc; clear; close all;
warning('off', 'all');
% add the path 
addpath ./misc
addpath ./SSN_subproblem
addpath ./matrix_produce
addpath ./algo_IO
addpath ./algorithm
addpath ./algo_IO/normal/
addpath ./algo_IO/dc_KyFan/
addpath ./toolbox/OptM/
addpath ./toolbox/manopt/manopt/tools/
addpath ./toolbox/manopt/manopt/manifolds/stiefel/
addpath ./libsvm-3.33/matlab/
addpath ./algorithm/normal/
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
mu = 0.05;
K = 50;
eta = 1e-8;
N = 1;
N = 50;

accuracy_MPGSA_dcKFan = NaN(N, 1);
accuracy_MPGSA_dcKFan_max = NaN(N, 1);
accuracy_almssn1 = NaN(N, 1);
accuracy_almssn2 = NaN(N, 1);
accuracy_origin = zeros(N, 1);
accuracy_MPGSA = NaN(N, 1);



% Preserve raw solver metrics; success masks control means and SVM use.
MPGSA.success = false(N,1);
MPGSA.svm_ready = false(N,1);
MPGSA.classified = false(N,1);
MPGSA_dcKFan.success = false(N,1);
MPGSA_dcKFan.svm_ready = false(N,1);
MPGSA_dcKFan.classified = false(N,1);
MPGSA_dcKFan_max.success = false(N,1);
MPGSA_dcKFan_max.svm_ready = false(N,1);
MPGSA_dcKFan_max.classified = false(N,1);

for test_id = 1:N
    disp(test_id);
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
    para.id = test_id;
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

    %train_data_shuffled = train_data;
    %train_label_shuffled = train_label;
    
    test_data = [test_class1; test_class2; test_class3; test_class4];

    % 求出矩阵X
    produce_problem_MPGSA_dcKFan = problem_4_classification(train_class1, train_class2, train_class3, train_class4, p, mu, false);
    produce_problem_MPGSA_dcKFan_max = produce_problem_MPGSA_dcKFan;
    produce_problem_MPGSA = produce_problem_MPGSA_dcKFan;
    produce_problem_almssn1 = produce_problem_MPGSA_dcKFan;
    
    
    % 为每一种算法设置正则化参数mu

    produce_problem_MPGSA_dcKFan.mu = 0.22;
    produce_problem_MPGSA_dcKFan_max.mu = 0.22;
    produce_problem_MPGSA.mu = 0.21;
    produce_problem_almssn1.mu = 0.21;
    
    fid = 1;
    fprintf(fid,'-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
    fprintf(fid,' Alg      *****************     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ********** ||V||_F ******* SSN_num *** SSN_inexact_num *** lines_inexact_num\n');
    MPGSA_dcKFan_option = set_option(produce_problem_MPGSA_dcKFan, 'MPGSA_dcKFan');
    MPGSA_dcKFan_max_option = set_option(produce_problem_MPGSA_dcKFan_max, 'MPGSA_dcKFan_max');
    MPGSA_option = set_option(produce_problem_MPGSA, 'MPGSA');
    MPGSA_dcKFan_option.K = K;
    MPGSA_dcKFan_max_option.K = K;
    MPGSA_dcKFan_max_option.eta = eta;
    [MPGSA_dcKFan_output, flag_succ.MPGSA_dcKFan] = algo_MPGSA_dcKFan(MPGSA_dcKFan_option);
    [MPGSA_dcKFan_max_output, flag_succ.MPGSA_dcKFan_max] = algo_MPGSA_dcKFan_max(MPGSA_dcKFan_max_option);

    fprintf(fid,'---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
    fprintf(fid,' Alg      *********     Iter ************  Fval ********** Cputime ****** Sparsity *********** LineSearch ******* SSN_num ********** ||V||_F *** SSN_inexact_num *** lines_inexact_num\n');

    [MPGSA_output, flag_succ.MPGSA] = algo_IO_normal(MPGSA_option , 'MPGSA');
    
    MPGSA.flag(test_id) = flag_succ.MPGSA;
    [MPGSA.success(test_id), MPGSA.stop_reason{test_id}] = ...
        experiment_solver_status(MPGSA_output, flag_succ.MPGSA, [n,p]);
    MPGSA.classification_reason{test_id} = MPGSA.stop_reason{test_id};
    MPGSA_X = [];
    if isfield(MPGSA_output, 'X')
        MPGSA_X = MPGSA_output.X;
    end
    if ~MPGSA.success(test_id)
        fprintf(fid, 'MPGSA trial %d excluded: %s.\n', ...
            test_id, MPGSA.stop_reason{test_id});
    end
    MPGSA.F(test_id) = MPGSA_output.fval;   
    MPGSA.iter(test_id) = MPGSA_output.iter;
    MPGSA.times(test_id) = MPGSA_output.time;   
    MPGSA.sparse(test_id) = MPGSA_output.spar;  

    MPGSA_dcKFan.F(test_id) = MPGSA_dcKFan_output.fval;   MPGSA_dcKFan.iter(test_id) = MPGSA_dcKFan_output.iter;
    MPGSA_dcKFan.times(test_id) = MPGSA_dcKFan_output.time;   MPGSA_dcKFan.sparse(test_id) = MPGSA_dcKFan_output.spar;
    MPGSA_dcKFan.flag(test_id) = flag_succ.MPGSA_dcKFan;
    [MPGSA_dcKFan.success(test_id), MPGSA_dcKFan.stop_reason{test_id}] = ...
        experiment_solver_status(MPGSA_dcKFan_output, flag_succ.MPGSA_dcKFan, [n,p]);
    MPGSA_dcKFan.classification_reason{test_id} = MPGSA_dcKFan.stop_reason{test_id};
    MPGSA_dcKFan_X = [];
    if isfield(MPGSA_dcKFan_output, 'X')
        MPGSA_dcKFan_X = MPGSA_dcKFan_output.X;
    end
    if ~MPGSA_dcKFan.success(test_id)
        fprintf(fid, 'MPGSA_dcKFan trial %d excluded: %s.\n', ...
            test_id, MPGSA_dcKFan.stop_reason{test_id});
    end


    MPGSA_dcKFan_max.F(test_id) = MPGSA_dcKFan_max_output.fval;   MPGSA_dcKFan_max.iter(test_id) = MPGSA_dcKFan_max_output.iter;
    MPGSA_dcKFan_max.times(test_id) = MPGSA_dcKFan_max_output.time;   MPGSA_dcKFan_max.sparse(test_id) = MPGSA_dcKFan_max_output.spar;  
    MPGSA_dcKFan_max.flag(test_id) = flag_succ.MPGSA_dcKFan_max;
    [MPGSA_dcKFan_max.success(test_id), MPGSA_dcKFan_max.stop_reason{test_id}] = ...
        experiment_solver_status(MPGSA_dcKFan_max_output, flag_succ.MPGSA_dcKFan_max, [n,p]);
    MPGSA_dcKFan_max.classification_reason{test_id} = MPGSA_dcKFan_max.stop_reason{test_id};
    MPGSA_dcKFan_max_X = [];
    if isfield(MPGSA_dcKFan_max_output, 'X')
        MPGSA_dcKFan_max_X = MPGSA_dcKFan_max_output.X;
    end
    if ~MPGSA_dcKFan_max.success(test_id)
        fprintf(fid, 'MPGSA_dcKFan_max trial %d excluded: %s.\n', ...
            test_id, MPGSA_dcKFan_max.stop_reason{test_id});
    end
    

    F = MPGSA_output.fvals;
    almssn1_option = set_option(produce_problem_almssn1, 'almssn_1', F);
    almssn2_option = set_option(produce_problem_almssn1, 'almssn_2', F);
    [almssn1_output, flag_succ.almssn1] = algo_IO_normal(almssn1_option,'almssn');
    [almssn2_output, flag_succ.almssn2] = algo_IO_normal(almssn2_option,'almssn');

   
    almssn1.F(test_id) = almssn1_output.fval;   
    almssn1.iter(test_id) = almssn1_output.iteration;
    almssn1.times(test_id) = almssn1_output.time;   
    almssn1.sparse(test_id) = almssn1_output.spar;  
    [almssn1.success(test_id), almssn1.stop_reason{test_id}] = ...
        experiment_solver_status(almssn1_output, flag_succ.almssn1, [n,p]);
    almssn1.primal_error(test_id) = almssn1_output.primal_error;
    almssn1.stationarity_error(test_id) = almssn1_output.stationarity_error;
    almssn1.classified(test_id) = false;
    if almssn1.success(test_id)
        train_projected = train_data_shuffled * almssn1_output.X;
        test_projected = test_data * almssn1_output.X;
        if all(isfinite(train_projected(:))) && all(isfinite(test_projected(:)))
            model_almssn = svmtrain(train_label_shuffled, train_projected, '-s 0 -t 0 -c 1 -b 1 -q');
            [~, accuracy_almssn, ~] = svmpredict(test_label, test_projected, model_almssn, '-b 1 -q');
            accuracy_almssn1(test_id) = accuracy_almssn(1);
            almssn1.classified(test_id) = isfinite(accuracy_almssn1(test_id));
        end
    else
        fprintf(fid, 'ALMSN1 trial %d excluded: %s.\n', test_id, almssn1.stop_reason{test_id});
    end

    almssn2.F(test_id) = almssn2_output.fval;   
    almssn2.iter(test_id) = almssn2_output.iteration;
    almssn2.times(test_id) = almssn2_output.time;   
    almssn2.sparse(test_id) = almssn2_output.spar;  
    [almssn2.success(test_id), almssn2.stop_reason{test_id}] = ...
        experiment_solver_status(almssn2_output, flag_succ.almssn2, [n,p]);
    almssn2.primal_error(test_id) = almssn2_output.primal_error;
    almssn2.stationarity_error(test_id) = almssn2_output.stationarity_error;
    almssn2.classified(test_id) = false;
    if almssn2.success(test_id)
        train_projected = train_data_shuffled * almssn2_output.X;
        test_projected = test_data * almssn2_output.X;
        if all(isfinite(train_projected(:))) && all(isfinite(test_projected(:)))
            model_almssn = svmtrain(train_label_shuffled, train_projected, '-s 0 -t 0 -c 1 -b 1 -q');
            [~, accuracy_almssn, ~] = svmpredict(test_label, test_projected, model_almssn, '-b 1 -q');
            accuracy_almssn2(test_id) = accuracy_almssn(1);
            almssn2.classified(test_id) = isfinite(accuracy_almssn2(test_id));
        end
    else
        fprintf(fid, 'ALMSN2 trial %d excluded: %s.\n', test_id, almssn2.stop_reason{test_id});
    end

    %return;
    %给数据集降维
    if MPGSA_dcKFan.success(test_id)
        train_data_MPGSA_dcKFan_shuffled = train_data_shuffled * MPGSA_dcKFan_X;
        test_data_MPGSA_dcKFan = test_data * MPGSA_dcKFan_X;
        MPGSA_dcKFan.svm_ready(test_id) = ...
            all(isfinite(train_data_MPGSA_dcKFan_shuffled(:))) && all(isfinite(test_data_MPGSA_dcKFan(:)));
        if ~MPGSA_dcKFan.svm_ready(test_id)
            MPGSA_dcKFan.classification_reason{test_id} = 'nonfinite_projection';
            fprintf(fid, 'MPGSA_dcKFan trial %d SVM skipped: nonfinite projection.\n', test_id);
        end
    end
    if MPGSA_dcKFan_max.success(test_id)
        train_data_MPGSA_dcKFan_max_shuffled = train_data_shuffled * MPGSA_dcKFan_max_X;
        test_data_MPGSA_dcKFan_max = test_data * MPGSA_dcKFan_max_X;
        MPGSA_dcKFan_max.svm_ready(test_id) = ...
            all(isfinite(train_data_MPGSA_dcKFan_max_shuffled(:))) && all(isfinite(test_data_MPGSA_dcKFan_max(:)));
        if ~MPGSA_dcKFan_max.svm_ready(test_id)
            MPGSA_dcKFan_max.classification_reason{test_id} = 'nonfinite_projection';
            fprintf(fid, 'MPGSA_dcKFan_max trial %d SVM skipped: nonfinite projection.\n', test_id);
        end
    end
    if MPGSA.success(test_id)
        train_data_MPGSA_shuffled = train_data_shuffled * MPGSA_X;
        test_data_MPGSA = test_data * MPGSA_X;
        MPGSA.svm_ready(test_id) = ...
            all(isfinite(train_data_MPGSA_shuffled(:))) && all(isfinite(test_data_MPGSA(:)));
        if ~MPGSA.svm_ready(test_id)
            MPGSA.classification_reason{test_id} = 'nonfinite_projection';
            fprintf(fid, 'MPGSA trial %d SVM skipped: nonfinite projection.\n', test_id);
        end
    end
    

    %SVM
    % 训练模型
    %model_origin = svmtrain(train_label_shuffled, train_data_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    if MPGSA_dcKFan.svm_ready(test_id)
        model_MPGSA_dcKFan = svmtrain(train_label_shuffled, train_data_MPGSA_dcKFan_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    end
    if MPGSA_dcKFan_max.svm_ready(test_id)
        model_MPGSA_dcKFan_max = svmtrain(train_label_shuffled, train_data_MPGSA_dcKFan_max_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    end
    if MPGSA.svm_ready(test_id)
        model_MPGSA = svmtrain(train_label_shuffled, train_data_MPGSA_shuffled, '-s 0 -t 0 -c 1 -b 1 -q');
    end
    
    % 测试模型并直接获取准确率

    %[~, accuracy_origin1, ~] = svmpredict(test_label, test_data, model_origin, '-b 1 -q');
    if MPGSA_dcKFan.svm_ready(test_id)
        [~, accuracy_MPGSA_dcKFan1, ~] = svmpredict(test_label, test_data_MPGSA_dcKFan, model_MPGSA_dcKFan, '-b 1 -q');
    end
    if MPGSA_dcKFan_max.svm_ready(test_id)
        [~, accuracy_MPGSA_dcKFan_max1, ~] = svmpredict(test_label, test_data_MPGSA_dcKFan_max, model_MPGSA_dcKFan_max, '-b 1 -q');
    end
    if MPGSA.svm_ready(test_id)
        [~, accuracy_MPGSA1, ~] = svmpredict(test_label, test_data_MPGSA , model_MPGSA, '-b 1 -q');
    end
    
    
    % 保存准确率到指定索引
    %accuracy_origin(test_id) = accuracy_origin1(1);
    if MPGSA_dcKFan.svm_ready(test_id)
        accuracy_MPGSA_dcKFan(test_id) = accuracy_MPGSA_dcKFan1(1);
        MPGSA_dcKFan.classified(test_id) = isfinite(accuracy_MPGSA_dcKFan(test_id));
        if MPGSA_dcKFan.classified(test_id)
            MPGSA_dcKFan.classification_reason{test_id} = 'classified';
        else
            MPGSA_dcKFan.classification_reason{test_id} = 'nonfinite_accuracy';
        end
    end
    if MPGSA_dcKFan_max.svm_ready(test_id)
        accuracy_MPGSA_dcKFan_max(test_id) = accuracy_MPGSA_dcKFan_max1(1);
        MPGSA_dcKFan_max.classified(test_id) = isfinite(accuracy_MPGSA_dcKFan_max(test_id));
        if MPGSA_dcKFan_max.classified(test_id)
            MPGSA_dcKFan_max.classification_reason{test_id} = 'classified';
        else
            MPGSA_dcKFan_max.classification_reason{test_id} = 'nonfinite_accuracy';
        end
    end
    if MPGSA.svm_ready(test_id)
        accuracy_MPGSA(test_id) = accuracy_MPGSA1(1);
        MPGSA.classified(test_id) = isfinite(accuracy_MPGSA(test_id));
        if MPGSA.classified(test_id)
            MPGSA.classification_reason{test_id} = 'classified';
        else
            MPGSA.classification_reason{test_id} = 'nonfinite_accuracy';
        end
    end
    

end
%average_accuracy_origin = mean(accuracy_origin)
fprintf(1, 'MPGSA means include successful runs only; no successful runs gives NaN.\n');
fprintf(1, 'MPGSA convergence successes: %d/%d; failures: %d; valid SVM accuracies: %d/%d.\n', ...
    sum(MPGSA.success), N, sum(~MPGSA.success), sum(MPGSA.classified), N);
fprintf(1, 'MPGSA_dcKFan convergence successes: %d/%d; failures: %d; valid SVM accuracies: %d/%d.\n', ...
    sum(MPGSA_dcKFan.success), N, sum(~MPGSA_dcKFan.success), sum(MPGSA_dcKFan.classified), N);
fprintf(1, 'MPGSA_dcKFan_max convergence successes: %d/%d; failures: %d; valid SVM accuracies: %d/%d.\n', ...
    sum(MPGSA_dcKFan_max.success), N, sum(~MPGSA_dcKFan_max.success), sum(MPGSA_dcKFan_max.classified), N);

fprintf(1, 'ALMSN1 convergence successes: %d/%d; failures: %d; valid SVM accuracies: %d/%d.\n', ...
    sum(almssn1.success), N, sum(~almssn1.success), sum(almssn1.classified), N);
fprintf(1, 'ALMSN2 convergence successes: %d/%d; failures: %d; valid SVM accuracies: %d/%d.\n', ...
    sum(almssn2.success), N, sum(~almssn2.success), sum(almssn2.classified), N);
average_accuracy_MPGSA = experiment_success_mean(accuracy_MPGSA, MPGSA.success & MPGSA.classified)
average_accuracy_almssn1 = experiment_success_mean(accuracy_almssn1, almssn1.success & almssn1.classified)
average_accuracy_almssn2 = experiment_success_mean(accuracy_almssn2, almssn2.success & almssn2.classified)
average_accuracy_MPGSA_dcKFan = experiment_success_mean(accuracy_MPGSA_dcKFan, MPGSA_dcKFan.success & MPGSA_dcKFan.classified)
average_accuracy_MPGSA_dcKFan_max = experiment_success_mean(accuracy_MPGSA_dcKFan_max, MPGSA_dcKFan_max.success & MPGSA_dcKFan_max.classified)


id_n = 1;
% iter
iter.MPGSA(id_n) =  experiment_success_mean(MPGSA.iter, MPGSA.success);
iter.almssn1(id_n) = experiment_success_mean(almssn1.iter, almssn1.success);
iter.almssn2(id_n) = experiment_success_mean(almssn2.iter, almssn2.success);
iter.MPGSA_dcKFan(id_n) = experiment_success_mean(MPGSA_dcKFan.iter, MPGSA_dcKFan.success);
iter.MPGSA_dcKFan_max(id_n) = experiment_success_mean(MPGSA_dcKFan_max.iter, MPGSA_dcKFan_max.success);

% fval
Fval.MPGSA(id_n) = experiment_success_mean(MPGSA.F, MPGSA.success);
Fval.almssn1(id_n) = experiment_success_mean(almssn1.F, almssn1.success);
Fval.almssn2(id_n) = experiment_success_mean(almssn2.F, almssn2.success);
Fval.MPGSA_dcKFan(id_n) = experiment_success_mean(MPGSA_dcKFan.F, MPGSA_dcKFan.success);
Fval.MPGSA_dcKFan_max(id_n) = experiment_success_mean(MPGSA_dcKFan_max.F, MPGSA_dcKFan_max.success);


% time
time.MPGSA(id_n) = experiment_success_mean(MPGSA.times, MPGSA.success);
time.almssn1(id_n) = experiment_success_mean(almssn1.times, almssn1.success);
time.almssn2(id_n) = experiment_success_mean(almssn2.times, almssn2.success);
time.MPGSA_dcKFan(id_n) = experiment_success_mean(MPGSA_dcKFan.times, MPGSA_dcKFan.success);
time.MPGSA_dcKFan_max(id_n) = experiment_success_mean(MPGSA_dcKFan_max.times, MPGSA_dcKFan_max.success);



% sparsity
sparsity.MPGSA(id_n) = experiment_success_mean(MPGSA.sparse, MPGSA.success);
sparsity.almssn1(id_n) = experiment_success_mean(almssn1.sparse, almssn1.success);
sparsity.almssn2(id_n) = experiment_success_mean(almssn2.sparse, almssn2.success);
sparsity.MPGSA_dcKFan(id_n) = experiment_success_mean(MPGSA_dcKFan.sparse, MPGSA_dcKFan.success);
sparsity.MPGSA_dcKFan_max(id_n) = experiment_success_mean(MPGSA_dcKFan_max.sparse, MPGSA_dcKFan_max.success);





%% print out the average result
fid = 1;

fprintf(fid,'---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n');
fprintf(fid,' Alg      *********     Iter ************  Fval ********** Cputime ****** Sparsity ***********\n');
print_format = 'MPGSA:               %5.3f          %5.6e          %5.4f         %5.6f           \n';
fprintf(fid,print_format, iter.MPGSA(id_n), Fval.MPGSA(id_n), time.MPGSA(id_n),sparsity.MPGSA(id_n));
print_format = 'Lsq-I:               %5.3f          %5.6e          %5.4f      %5.6f     \n';
fprintf(fid,print_format, iter.almssn1(id_n), Fval.almssn1(id_n), time.almssn1(id_n),sparsity.almssn1(id_n));
print_format = 'Lsq-II:              %5.3f          %5.6e          %5.4f       %5.6f           \n';
fprintf(fid,print_format, iter.almssn2(id_n), Fval.almssn2(id_n), time.almssn2(id_n),sparsity.almssn2(id_n));
print_format = 'MPGSA_dcKFan:        %5.3f          %5.6e          %5.4f         %5.6f          \n';
fprintf(fid,print_format, iter.MPGSA_dcKFan(id_n), Fval.MPGSA_dcKFan(id_n), time.MPGSA_dcKFan(id_n),sparsity.MPGSA_dcKFan(id_n));
print_format = 'MPGSA_dcKFan_max:    %5.3f          %5.6e          %5.4f         %5.6f            \n';
fprintf(fid,print_format, iter.MPGSA_dcKFan_max(id_n), Fval.MPGSA_dcKFan_max(id_n), time.MPGSA_dcKFan_max(id_n),sparsity.MPGSA_dcKFan_max(id_n));


